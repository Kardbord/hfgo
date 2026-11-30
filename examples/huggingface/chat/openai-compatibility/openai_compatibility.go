package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"slices"
	"strings"

	"github.com/Kardbord/hfgo/v4"
	"github.com/Kardbord/hfgo/v4/hfopts"
	"github.com/Kardbord/hfgo/v4/hftypes"
)

const Model = "openrouter/free"

// This example demonstrates using the SDK with an OpenAI-compatible
// endpoint (OpenRouter) for multi-turn streaming chat.
//
// Note that "OpenAI-compatible" only guarantees the same request/response
// structure, not the same semantics. For example, Hugging Face-specific
// suffixes (e.g. ':novita' in deepseek-ai/DeepSeek-V4.1-Flash:novita) may be
// rejected or misinterpreted by other compatible APIs.
//
// Also note that this example reads a different environment variable than
// most other examples (OPENROUTER_TOKEN vs HF_TOKEN).
func main() {
	chatClient := NewChatClient(
		"You are a friendly chat bot whose purpose is to chat banally with users. Always respond in no more than two brief sentences.",
	)
	if err := chatClient.Chat(); err != nil {
		log.Fatalf("ChatClient encountered an error: %v\n", err)
	}
}

type ChatClient struct {
	hfClient hfgo.Client
	scanner  *bufio.Scanner
	history  []hftypes.ChatMessage
}

func NewChatClient(sysPrompt string) ChatClient {
	const tokenEnv = "OPENROUTER_TOKEN"
	token := os.Getenv(tokenEnv)
	if token == "" {
		log.Fatalf("%s environment variable is not set\n", tokenEnv)
	}

	chatClient := ChatClient{
		hfClient: hfgo.NewClient(
			// Because the HuggingFace chat completions endpoint is OpenAI-compatible,
			// we can use the SDK with other OpenAI-compatible endpoints.
			hfopts.WithBaseURL("https://openrouter.ai/api"),
			hfopts.WithToken(token),
			hfopts.WithModel(Model),
		),
		scanner: bufio.NewScanner(os.Stdin),
		history: make([]hftypes.ChatMessage, 1, 20),
	}

	chatClient.history[0] = hftypes.ChatMessage{
		Role: "system",
		Content: hftypes.ChatMessageContent{
			Text: &sysPrompt,
		},
	}

	return chatClient
}

func (chatClient *ChatClient) Chat() error {
	fmt.Println("Welcome to this chat bot example! Press Ctrl+d at any time to exit.")
	fmt.Println("Initializing...")
	stream, err := chatClient.hfClient.ChatStream(
		context.Background(),
		hftypes.ChatRequest{
			Messages: slices.Clone(chatClient.history),
		},
	)
	if err != nil {
		if stream != nil {
			_ = stream.Close()
		}

		return err
	}

	err = chatClient.recv(stream)
	_ = stream.Close()
	if err != nil {
		return err
	}

	fmt.Print("\n> ")
	for chatClient.scanner.Scan() {
		input := strings.TrimSpace(chatClient.scanner.Text())
		if input == "" {
			fmt.Print("\n> ")

			continue
		}

		stream, err := chatClient.prompt(input)
		if err != nil {
			if stream != nil {
				_ = stream.Close()
			}

			return err
		}

		err = chatClient.recv(stream)
		_ = stream.Close()
		if err != nil {
			return err
		}

		fmt.Print("\n> ")
	}
	fmt.Println()

	return chatClient.scanner.Err()
}

func (chatClient *ChatClient) prompt(input string) (*hftypes.ChatStream, error) {
	chatClient.history = append(chatClient.history, hftypes.ChatMessage{
		Role: "user",
		Content: hftypes.ChatMessageContent{
			Text: &input,
		},
	})

	return chatClient.hfClient.ChatStream(
		context.Background(),
		hftypes.ChatRequest{
			Messages: slices.Clone(chatClient.history),
		},
	)
}

func (chatClient *ChatClient) recv(stream *hftypes.ChatStream) error {
	response := strings.Builder{}
	for {
		chunk, err := stream.Recv(context.Background())
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}

			return err
		}

		chunkContent := ""
		if len(chunk.Choices) > 0 && chunk.Choices[0].Delta.Content != nil {
			chunkContent = *chunk.Choices[0].Delta.Content
		}
		response.WriteString(chunkContent)
		fmt.Print(chunkContent)
	}

	chatClient.history = append(chatClient.history, hftypes.ChatMessage{
		Role: "assistant",
		Content: hftypes.ChatMessageContent{
			Text: new(response.String()),
		},
	})

	return nil
}
