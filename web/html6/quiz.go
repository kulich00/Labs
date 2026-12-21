package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"strings"
)

type questionText struct {
	Text    string   `json:"question"`
	Options []string `json:"options"`
}

type quizQuestion struct {
	questionText
	CorrectIndex *int `json:"correctIndex"`
}

type quizResult struct {
	Score int `json:"score"`
	Total int `json:"total"`
}

func loadQuestions(path string) ([]quizQuestion, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}

	var questions []quizQuestion
	if err := json.Unmarshal(data, &questions); err != nil {
		return nil, err
	}
	if len(questions) == 0 {
		return nil, errors.New("список вопросов пуст")
	}

	for i, question := range questions {
		if strings.TrimSpace(question.Text) == "" || len(question.Options) < 2 ||
			question.CorrectIndex == nil || *question.CorrectIndex < 0 || *question.CorrectIndex >= len(question.Options) {
			return nil, fmt.Errorf("некорректный вопрос №%d", i+1)
		}
	}
	return questions, nil
}

func registerQuiz(mux *http.ServeMux, questions []quizQuestion) {
	publicQuestions := make([]questionText, len(questions))
	for i, question := range questions {
		publicQuestions[i] = question.questionText
	}

	mux.HandleFunc("GET /api/questions", func(w http.ResponseWriter, r *http.Request) {
		if len(questions) == 0 {
			http.Error(w, "Вопросы недоступны", http.StatusServiceUnavailable)
			return
		}
		writeJSON(w, publicQuestions)
	})

	mux.HandleFunc("POST /api/result", func(w http.ResponseWriter, r *http.Request) {
		if len(questions) == 0 {
			http.Error(w, "Вопросы недоступны", http.StatusServiceUnavailable)
			return
		}
		var submission struct {
			Answers []*int `json:"answers"`
		}
		body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, 64*1024))
		var sizeError *http.MaxBytesError
		if errors.As(err, &sizeError) {
			http.Error(w, "Слишком большой запрос", http.StatusRequestEntityTooLarge)
			return
		}
		if err != nil || json.Unmarshal(body, &submission) != nil || len(submission.Answers) != len(questions) {
			http.Error(w, "Ожидается один ответ на каждый вопрос", http.StatusBadRequest)
			return
		}

		result := quizResult{Total: len(questions)}
		for i, answer := range submission.Answers {
			question := questions[i]
			if answer == nil || *answer < 0 || *answer >= len(question.Options) {
				http.Error(w, fmt.Sprintf("Некорректный ответ на вопрос №%d", i+1), http.StatusBadRequest)
				return
			}
			if *answer == *question.CorrectIndex {
				result.Score++
			}
		}
		writeJSON(w, result)
	})
}

func writeJSON(w http.ResponseWriter, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	if err := json.NewEncoder(w).Encode(value); err != nil {
		log.Printf("Не удалось отправить JSON: %v", err)
	}
}
