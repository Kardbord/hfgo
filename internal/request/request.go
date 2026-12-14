package request

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/url"
	"strings"
	"unicode/utf8"

	"github.com/Kardbord/hfgo/v4/hferrors"
	"github.com/Kardbord/hfgo/v4/internal/utils"
)

// Params carries the transport-level configuration for one HTTP request.
// It is the transport's only view of caller configuration: provider, model,
// and other task-level settings live in hfopts.Options and are projected
// into Params by the layers that own them. The per-request context is passed
// explicitly to the request functions and is not carried by Params.
//
// Params is a value type; Headers is defensively copied when the request is
// built, so callers may retain or mutate their header maps independently.
type Params struct {
	// HTTPClient is the client used to send the request. A nil client is a
	// configuration error reported by [Params.Validate].
	HTTPClient *http.Client

	// BaseURL is the base URL that request paths are joined against.
	BaseURL string

	// UserAgent is sent as the User-Agent header when non-empty.
	UserAgent string

	// Token is sent as a Bearer Authorization header when non-empty.
	Token string

	// Headers are additional request headers applied over the built-in
	// ones. Values for the same key set here replace the built-in values.
	Headers http.Header

	// MaxResponseBodyBytes caps how much of any response body is buffered,
	// including the body captured in [hferrors.APIError] for 4xx/5xx
	// responses. Values <= 0 fall back to [DefaultMaxResponseBodyBytes].
	MaxResponseBodyBytes int64
}

// Validate performs the transport-level sanity checks that must hold before
// any HTTP request is dispatched: the HTTP client must not be nil, and
// BaseURL must parse with a scheme and host, without query parameters or a
// fragment.
func (p Params) Validate() error {
	return validateTransport(p.HTTPClient, p.BaseURL)
}

// ValidateTransportConfig validates transport-level settings without building
// a Params value. It applies the same checks as [Params.Validate].
func ValidateTransportConfig(httpClient *http.Client, baseURL string) error {
	return validateTransport(httpClient, baseURL)
}

func validateTransport(httpClient *http.Client, baseURL string) error {
	if httpClient == nil {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: "http client must not be nil",
			Err:     nil,
		}
	}

	parsedURL, err := url.Parse(baseURL)
	if err != nil {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("invalid base URL %q", baseURL),
			Err:     err,
		}
	}
	if parsedURL.Scheme == "" {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("base URL %q is missing a scheme (e.g. https://)", baseURL),
			Err:     nil,
		}
	}
	if parsedURL.Host == "" {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("base URL %q is missing a host", baseURL),
			Err:     nil,
		}
	}
	if parsedURL.RawQuery != "" {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: "base URL must not contain query parameters",
			Err:     errors.New("query params not allowed in BaseURL"),
		}
	}
	if parsedURL.Fragment != "" {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: "base URL must not contain a fragment",
			Err:     errors.New("fragment not allowed in BaseURL"),
		}
	}

	return nil
}

// UnauthenticatedParams carries the transport configuration for a request
// that must be sent without caller credentials. It deliberately has no Token
// or Headers field, so the caller's bearer token and custom headers cannot be
// attached through it: unauthenticated requests are structurally prevented
// from leaking credentials. The only headers such a request carries are the
// User-Agent and the headers supplied explicitly per call.
type UnauthenticatedParams struct {
	// HTTPClient is the client used to send the request. A nil client is a
	// configuration error reported by [UnauthenticatedParams.Validate].
	HTTPClient *http.Client

	// UserAgent is sent as the User-Agent header when non-empty.
	UserAgent string

	// MaxResponseBodyBytes caps how much of any response body is buffered,
	// including the body captured in [hferrors.APIError] for 4xx/5xx
	// responses. This setting carries no credentials, so unlike the absent
	// Token and Headers fields it is safe to expose here. Values <= 0 fall
	// back to [DefaultMaxResponseBodyBytes].
	MaxResponseBodyBytes int64
}

// Validate performs the transport-level sanity checks that must hold before
// an unauthenticated request is dispatched: the HTTP client must not be nil.
func (p UnauthenticatedParams) Validate() error {
	if p.HTTPClient == nil {
		return &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: "http client must not be nil",
			Err:     nil,
		}
	}

	return nil
}

// Do performs an HTTP request with the provided context and params and
// returns the response. It creates a new HTTP request with the given method,
// path, and body, adds authorization and custom headers, and executes the
// request using the configured HTTP client.
// For HTTP status codes >= 400, it returns an *hferrors.APIError.
// The caller must close resp.Body on success.
func Do(
	ctx context.Context,
	params Params,
	method string,
	path string,
	body io.Reader,
) (*http.Response, error) {
	resp, err := DoRaw(ctx, params, method, path, body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= http.StatusBadRequest {
		apiErr, apiErrErr := APIErrorFromResponse(resp, method, params.MaxResponseBodyBytes)
		if apiErrErr != nil {
			return nil, apiErrErr
		}

		return nil, apiErr
	}

	return resp, nil
}

// apiErrorMessageCapBytes caps how much of the response body is inlined into
// [hferrors.APIError.Message] so error strings stay log-friendly. The full
// (MaxResponseBodyBytes-capped) body remains available in
// [hferrors.APIError.Body].
const apiErrorMessageCapBytes = 4 * 1024 // 4 KiB

// APIErrorFromResponse builds an *hferrors.APIError from a 4xx/5xx response.
// The response body is read eagerly into the error: [hferrors.APIError.Body]
// holds the buffered bytes (capped at maxBytes; values <= 0 fall back to
// [DefaultMaxResponseBodyBytes]), and [hferrors.APIError.Message] carries the
// status text followed by a smaller, log-friendly truncation of the body.
// resp.Body is always drained (within the drain budget) and closed by this
// function, so the underlying connection can be reused when the error body is
// small enough.
//
// If reading the body fails mid-way (for example a connection reset), Body is
// nil and Message falls back to plain status text; the read error itself is
// not surfaced, because the HTTP-level failure the APIError reports already
// describes what the caller needs to handle. Caller cancellation and deadline
// expiry during the read are the exception: they surface as the context
// error (matching errors.Is), so callers can distinguish "gave up" from
// "server failed". resp.Body is always closed.
func APIErrorFromResponse(
	resp *http.Response,
	method string,
	maxBytes int64,
) (*hferrors.APIError, error) {
	reqURL := ""
	if resp.Request != nil && resp.Request.URL != nil {
		reqURL = resp.Request.URL.String()
	}

	body, truncated, err := readResponseBodyTruncated(resp.Body, maxBytes)
	DrainAndCloseBody(resp.Body, maxBytes)
	if err != nil &&
		(errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)) {
		// The read error carries caller cancellation or deadline expiry;
		// returning a bare APIError would silently convert "caller gave up"
		// into "server failed".
		return nil, err
	}
	if len(body) == 0 {
		body = nil
	}
	message := http.StatusText(resp.StatusCode)
	if err == nil && len(body) > 0 {
		if bodyText := messageBody(body, truncated); bodyText != "" {
			message = message + ": " + bodyText
		}
	}

	return &hferrors.APIError{
		StatusCode: resp.StatusCode,
		Message:    message,
		Body:       body,
		Headers:    utils.CloneHeader(resp.Header),
		Method:     method,
		URL:        reqURL,
	}, nil
}

// messageBody renders the body portion of [hferrors.APIError.Message]. It
// removes control bytes (including newlines) from a copy so server-controlled
// bytes cannot forge log lines — the full body in [hferrors.APIError.Body] is
// untouched — then truncates that copy to apiErrorMessageCapBytes
// independently of the full-body cap so error strings stay small even when
// the caller raised MaxResponseBodyBytes, backing off to a rune boundary so a
// multi-byte character is never split mid-sequence. A marker is appended
// whenever the rendered portion was cut short.
func messageBody(body []byte, truncated bool) string {
	filtered := stripControlBytes(body)
	wasTruncated := truncated
	if int64(len(filtered)) > apiErrorMessageCapBytes {
		filtered = filtered[:apiErrorMessageCapBytes]
		wasTruncated = true
	}
	if wasTruncated {
		// Back off to a rune boundary: strip any trailing partial rune,
		// including the orphan lead byte of a multi-byte character whose
		// continuation bytes were cut — RuneStart alone would leave that
		// lead byte behind, producing invalid UTF-8.
		for len(filtered) > 0 {
			r, size := utf8.DecodeLastRune(filtered)
			if r != utf8.RuneError || size != 1 {
				break
			}
			filtered = filtered[:len(filtered)-1]
		}
	}

	message := string(filtered)
	if wasTruncated {
		message += "... (truncated)"
	}

	return message
}

// stripControlBytes returns a copy of b with control bytes (< 0x20 and 0x7F)
// removed. It filters bytes rather than runes so that invalid UTF-8 in a
// binary error body cannot expand the message into replacement runes.
func stripControlBytes(b []byte) []byte {
	filtered := make([]byte, 0, len(b))
	for _, c := range b {
		if c < 0x20 || c == 0x7f {
			continue
		}

		filtered = append(filtered, c)
	}

	return filtered
}

// DoRaw performs an HTTP request with the provided context and params and
// returns the response without translating 4xx/5xx status codes into SDK
// errors. The caller must close resp.Body on success.
func DoRaw(
	ctx context.Context,
	params Params,
	method string,
	path string,
	body io.Reader,
) (*http.Response, error) {
	// Transport-level checks only: model and provider configuration are
	// task-level concerns enforced by the typed dispatch layer, and raw
	// requests legitimately run without them.
	if err := params.Validate(); err != nil {
		return nil, err
	}

	req, err := buildHTTPRequest(ctx, params, method, path, body)
	if err != nil {
		return nil, err
	}

	return executeRequest(params.HTTPClient, req)
}

func buildHTTPRequest(
	ctx context.Context,
	params Params,
	method, path string,
	body io.Reader,
) (*http.Request, error) {
	ctx = utils.NormalizeContext(ctx)

	reqURL, err := joinURL(params.BaseURL, path)
	if err != nil {
		if sdkErr, ok := errors.AsType[*hferrors.SDKError](err); ok {
			return nil, sdkErr
		}

		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("failed to join base URL %q with path %q", params.BaseURL, path),
			Err:     err,
		}
	}

	req, err := http.NewRequestWithContext(ctx, method, reqURL, body)
	if err != nil {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindInternal,
			Message: "failed to create HTTP request",
			Err:     err,
		}
	}

	if params.UserAgent != "" {
		req.Header.Set("User-Agent", params.UserAgent)
	}
	if params.Token != "" {
		req.Header.Set("Authorization", "Bearer "+params.Token)
	}
	req.Header = utils.OverrideHeaders(req.Header, params.Headers)

	return req, nil
}

func executeRequest(client *http.Client, req *http.Request) (*http.Response, error) {
	resp, err := client.Do(req)
	if err != nil {
		if resp != nil && resp.Body != nil {
			_ = resp.Body.Close()
		}

		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindTransport,
			Message: "request failed",
			Err:     err,
		}
	}
	if resp == nil {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindTransport,
			Message: "http client returned nil response without error",
			Err:     nil,
		}
	}

	if resp.Request == nil {
		resp.Request = req
	}
	if resp.Body == nil {
		resp.Body = http.NoBody
	}

	return resp, nil
}

// containsTraversalSegment reports whether any slash-delimited element of p is
// a parent ("..") or current (".") directory reference.
func containsTraversalSegment(p string) bool {
	for seg := range strings.SplitSeq(p, "/") {
		if seg == ".." || seg == "." {
			return true
		}
	}

	return false
}

// joinRelPath appends the relative path rel onto an existing URL base path,
// keeping the "/" separator when it is not already trailing.
func joinRelPath(basePath, rel string) string {
	if rel == "" {
		return basePath
	}
	if basePath == "" || strings.HasSuffix(basePath, "/") {
		return basePath + rel
	}

	return basePath + "/" + rel
}

// joinURL combines a base URL with a relative path while preserving query and fragment.
func joinURL(baseURL, path string) (string, error) {
	if path == "" {
		return baseURL, nil
	}
	parsedPath, err := url.Parse(path)
	if err != nil {
		return "", &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("invalid path %q", path),
			Err:     err,
		}
	}
	if parsedPath.Scheme != "" || parsedPath.Host != "" {
		return "", &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("path must be relative, got %q", path),
			Err:     nil,
		}
	}
	// Reject parent-directory and current-directory elements so the joined
	// path cannot escape the base URL. The stdlib path joiners clean such
	// segments away rather than rejecting them, so a raw ".." would silently
	// rewrite the effective request route.
	if containsTraversalSegment(parsedPath.Path) {
		return "", &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("path must not contain traversal segments, got %q", path),
			Err:     nil,
		}
	}

	base, err := url.Parse(baseURL)
	if err != nil {
		return "", &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindInternal,
			Message: fmt.Sprintf("failed to parse base URL %q", baseURL),
			Err:     err,
		}
	}
	// Append the relative path onto the base path, preserving the "/"
	// separators (provider/model names are multi-segment). url.URL.String
	// percent-escapes the path, so special characters can never alter the
	// route, while the traversal segments rejected above keep it inside the
	// base path. A query- or fragment-only path leaves the base path
	// unchanged.
	rel := strings.TrimPrefix(parsedPath.Path, "/")
	base.Path = joinRelPath(base.Path, rel)
	base.RawQuery = parsedPath.RawQuery
	base.Fragment = parsedPath.Fragment

	return base.String(), nil
}

// DoBytes performs an HTTP request with a byte slice body.
// It is a convenience wrapper around Do that converts the byte slice to an io.Reader.
// The caller must close resp.Body on success.
func DoBytes(
	ctx context.Context,
	params Params,
	method string,
	path string,
	data []byte,
) (*http.Response, error) {
	return Do(ctx, params, method, path, bytes.NewReader(data))
}

// DoUnauthenticated performs an HTTP request to an absolute URL without
// applying the caller's credentials. It exists for provider-owned follow-up
// URLs (for example signed CDN output links) that must be fetched without the
// API bearer token. The request carries only the User-Agent and the headers
// supplied explicitly; Authorization is never populated and is stripped
// defensively, and URLs with embedded user credentials are rejected.
// For HTTP status codes >= 400, it returns an *hferrors.APIError.
// The caller must close resp.Body on success.
func DoUnauthenticated(
	ctx context.Context,
	params UnauthenticatedParams,
	method string,
	rawURL string,
	headers http.Header,
	body io.Reader,
) (*http.Response, error) {
	resp, err := DoRawUnauthenticated(ctx, params, method, rawURL, headers, body)
	if err != nil {
		return nil, err
	}

	if resp.StatusCode >= http.StatusBadRequest {
		apiErr, apiErrErr := APIErrorFromResponse(resp, method, params.MaxResponseBodyBytes)
		if apiErrErr != nil {
			return nil, apiErrErr
		}

		return nil, apiErr
	}

	return resp, nil
}

// DoRawUnauthenticated performs an HTTP request to an absolute URL without
// applying the caller's credentials, and returns the response without
// translating 4xx/5xx status codes into SDK errors. See [DoUnauthenticated]
// for the credential rules. The caller must close resp.Body on success.
func DoRawUnauthenticated(
	ctx context.Context,
	params UnauthenticatedParams,
	method string,
	rawURL string,
	headers http.Header,
	body io.Reader,
) (*http.Response, error) {
	if err := params.Validate(); err != nil {
		return nil, err
	}

	req, err := buildUnauthenticatedRequest(ctx, params, method, rawURL, headers, body)
	if err != nil {
		return nil, err
	}

	return executeRequest(params.HTTPClient, req)
}

func buildUnauthenticatedRequest(
	ctx context.Context,
	params UnauthenticatedParams,
	method, rawURL string,
	headers http.Header,
	body io.Reader,
) (*http.Request, error) {
	ctx = utils.NormalizeContext(ctx)

	parsed, err := url.Parse(rawURL)
	if err != nil {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("invalid URL %q", rawURL),
			Err:     err,
		}
	}
	if parsed.Scheme == "" {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("URL must be absolute with a scheme and host, got %q", rawURL),
			Err:     nil,
		}
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("URL scheme must be http or https, got %q", rawURL),
			Err:     nil,
		}
	}
	if parsed.Host == "" {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("URL must include a host, got %q", rawURL),
			Err:     nil,
		}
	}
	// A URL with embedded user credentials (e.g. https://user:pass@host/)
	// would make the transport send a Basic Authorization header. The
	// message deliberately omits the URL so the error cannot echo
	// credentials back to logs.
	if parsed.User != nil {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: "URL must not carry user credentials",
			Err:     nil,
		}
	}

	req, err := http.NewRequestWithContext(ctx, method, rawURL, body)
	if err != nil {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindInternal,
			Message: "failed to create HTTP request",
			Err:     err,
		}
	}

	if params.UserAgent != "" {
		req.Header.Set("User-Agent", params.UserAgent)
	}
	req.Header = utils.OverrideHeaders(req.Header, headers)
	// Defense in depth: the only credential this SDK owns is the caller's
	// bearer token, which must never ride on an unauthenticated request.
	req.Header.Del("Authorization")

	return req, nil
}

// DefaultMaxResponseBodyBytes is the response-body size cap applied when no
// explicit cap is provided. It mirrors hfopts.DefaultMaxResponseBodyBytes,
// which cannot be imported here without an import cycle.
const DefaultMaxResponseBodyBytes int64 = 1 << 20 // 1 MiB

// ReadResponseBody reads the response body up to maxBytes and returns an error
// if the body is larger. If maxBytes is <= 0, DefaultMaxResponseBodyBytes is used.
// The caller is still responsible for closing resp.Body.
func ReadResponseBody(resp *http.Response, maxBytes int64) ([]byte, error) {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxResponseBodyBytes
	}

	bodyBytes, truncated, err := readResponseBodyTruncated(resp.Body, maxBytes)
	if err != nil {
		return nil, err
	}
	if truncated {
		return nil, &hferrors.SDKError{
			Kind:    hferrors.SDKErrorKindConfiguration,
			Message: fmt.Sprintf("response body exceeds max size (limit %d bytes)", maxBytes),
			Err:     nil,
		}
	}

	return bodyBytes, nil
}

// maxDrainBytes bounds how much of an abandoned response body is drained
// before closing it. Fully draining a body allows the HTTP connection to be
// reused; draining only a bounded amount avoids reading an arbitrarily large
// response after it has already been rejected.
const maxDrainBytes int64 = 32 << 10

// drainLimit returns the number of bytes to drain for the configured maximum
// response body size, capped at maxDrainBytes.
func drainLimit(maxResponseBodyBytes int64) int64 {
	if maxResponseBodyBytes <= 0 {
		maxResponseBodyBytes = DefaultMaxResponseBodyBytes
	}
	if maxResponseBodyBytes > maxDrainBytes {
		return maxDrainBytes
	}

	return maxResponseBodyBytes
}

// DrainAndCloseBody drains at most the configured limit and closes the body.
// The limit is the smaller of maxResponseBodyBytes and maxDrainBytes. If the
// remaining body fits within that budget, the underlying HTTP connection can be
// reused; otherwise it is abandoned.
func DrainAndCloseBody(body io.ReadCloser, maxResponseBodyBytes int64) {
	if body == nil || body == http.NoBody {
		return
	}
	_, _ = io.CopyN(io.Discard, body, drainLimit(maxResponseBodyBytes))
	_ = body.Close()
}

func readResponseBodyTruncated(
	reader io.Reader,
	maxBytes int64,
) (body []byte, truncated bool, err error) {
	if maxBytes <= 0 {
		maxBytes = DefaultMaxResponseBodyBytes
	}
	// LimitReader doesn't error on overflow; it just stops at the limit and returns EOF.
	// Read one extra byte so we can detect truncation by checking len(b) > maxBytes.
	limit := maxBytes
	if limit != math.MaxInt64 {
		limit++
	}
	limitReader := io.LimitReader(reader, limit)
	body, err = io.ReadAll(limitReader)
	if err != nil {
		return nil, false, wrapBodyReadError(err)
	}
	if int64(len(body)) > maxBytes {
		return body[:maxBytes], true, nil
	}

	return body, false, nil
}

// wrapBodyReadError classifies an error encountered while reading a response
// body. Context cancellation is preserved so callers can still match it with
// errors.Is, and an existing *hferrors.SDKError is returned unchanged.
func wrapBodyReadError(err error) error {
	if err == nil {
		return nil
	}
	if sdkErr, ok := errors.AsType[*hferrors.SDKError](err); ok {
		return sdkErr
	}
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return err
	}

	return &hferrors.SDKError{
		Kind:    hferrors.SDKErrorKindTransport,
		Message: "failed to read response body",
		Err:     err,
	}
}
