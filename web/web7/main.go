package main

import (
	"log"
	"net/http"
)

func main() {
	const addr = "127.0.0.1:8087"
	files := http.FileServer(http.Dir("."))
	http.Handle("GET /{$}", files)
	http.Handle("GET /style.css", files)
	http.Handle("GET /App.jsx", files)
	http.Handle("GET /Button.jsx", files)
	http.Handle("GET /Card.jsx", files)
	http.Handle("GET /Input.jsx", files)

	log.Printf("Запуск сервера на http://%s", addr)
	log.Fatal(http.ListenAndServe(addr, nil))
}
