package main

import (
	"log"
	"net/http"
)

func main() {
	files := http.FileServer(http.Dir("./images"))
	http.Handle("/images/", http.StripPrefix("/images/", files))

	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, "index.html")
	})

	err := http.ListenAndServe(":8080", nil)
	if err != nil {
		log.Fatal("ListenAndServe: ", err)
	}
}
