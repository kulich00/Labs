package main

import (
	"log"
	"net/http"
)

func main() {
	const addr = "127.0.0.1:8084"

	http.HandleFunc("GET /{$}", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "index.html")
	})
	http.HandleFunc("GET /style.css", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "style.css")
	})
	http.Handle("GET /assets/", http.StripPrefix("/assets/", http.FileServer(http.Dir("assets"))))

	log.Printf("Сервер запущен: http://%s", addr)
	log.Fatal(http.ListenAndServe(addr, nil))
}
