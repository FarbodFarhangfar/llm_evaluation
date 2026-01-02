# LLM Chat and Evaluation

A short description of your project: what it does and its purpose.

---

## Table of Contents

- [About](#about)
- [Installation](#installation)
- [Usage](#usage)
- [Technologies](#technologies)
- [Future](#future)

---

## About

This project is for the provided task, and its purpose is to have a friendly role-playing LLM with an evaluation system that scores the user's responses, assigning a score between 0 and 100, and producing structured output.

The code has comments and docstrings. Feel free to ask me anything about the code.

---

## Features

- Interactive LLM that encourages the user to talk.
- Multi-layer evaluation system with cosine similarity, LLM check, and score updates.
- FastAPI app with state handling and async capability.
- Redis state handler that keeps information for a certain amount of time.

---

## Installation

You need to install Docker on your system.  
That is all it requires.

---

## Usage

Go to the directory where `docker-compose` is and run:

```bash
docker compose up
```

The server runs on a simple HTML file that is accessible at:

http://localhost:8000/ OR http://127.0.0.1:8000/

You can chat with the LLM, and the evaluation results are structured in a JSON file.
The JSON can be accessed via the link below the chat or at the path /score/{session_id}.

## Technologies
OpenAI, Hugging Face, FastAPI, Redis, embeddings, Docker, etc.

## Future
The models can be run locally with minimum system requirements.

The evaluation system can run without the need for an LLM.

Can be connected to a database to keep user data, but a microservice approach is recommended rather than keeping it all here.

Evaluation can work better if the system runs with specific topics that do not change, allowing post-processing.

System can connect to a vector database for more customized responses.