package main

import (
	"fmt"
	"log"
	"net/http"
)

func main() {
	http.HandleFunc("/style.css", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "style.css")
	})
	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "index.html")
	})
	err := http.ListenAndServe(":8080", nil)

	fmt.Println("Server started at http://localhost:8080")

	if err != nil {
		log.Fatal("ListenAndServe: ", err)
	}
}
