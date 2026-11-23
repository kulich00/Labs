package main

import (
	"log"
	"net/http"
)

func main() {
	const addr = "127.0.0.1:8086"

	http.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "index.html")
	})
	http.HandleFunc("GET /style.css", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "style.css")
	})
	http.HandleFunc("GET /script.js", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "script.js")
	})
	http.HandleFunc("GET /questions.json", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		http.ServeFile(w, r, "questions.json")
	})

	log.Printf("Сервер запущен: http://%s", addr)
	log.Fatal(http.ListenAndServe(addr, nil))
}
