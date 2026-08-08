# SignBridge AI

## Version

v1.0

---

# Project Title

SignBridge AI:
AI-Assisted Emergency Communication Platform for Deaf and Speech-Impaired Individuals Using Dynamic Indian Sign Language Recognition

---

# Team Vision

Build a real-world communication platform that helps deaf and speech-impaired individuals communicate with emergency responders using Artificial Intelligence.

This project is **not** just a sign language recognizer.

It is a complete emergency communication ecosystem.

---

# Problem Statement

Millions of deaf and speech-impaired individuals struggle to communicate during emergencies.

Current emergency services depend on voice communication.

Existing sign-language recognition systems usually stop at converting gestures into text.

They do not provide an end-to-end emergency communication workflow.

---

# Proposed Solution

Develop an AI-powered communication platform where

User

↓

Performs Dynamic ISL Gestures

↓

AI Recognizes Gestures

↓

Generates Meaningful English Sentences

↓

Detects Emergency Intent

↓

Sends Live Request to Operator Dashboard

↓

Operator Responds

↓

User Receives Response

---

# Objectives

• Dynamic Indian Sign Language Recognition

• Intelligent Sentence Generation

• Text-to-Speech

• Emergency Detection

• Real-time Operator Dashboard

• Conversation History

• AI-assisted Emergency Communication

---

# Scope

The system recognizes a predefined vocabulary of dynamic ISL gestures.

It does NOT claim unrestricted sign language translation.

Future versions may support larger vocabularies.

---

# Technology Stack

Frontend

- React
- TypeScript
- Vite
- TailwindCSS
- React Router
- Zustand

Backend

- FastAPI
- Python
- WebSocket
- JWT
- Motor (MongoDB)

Artificial Intelligence

- TensorFlow
- MediaPipe Holistic
- OpenCV
- NumPy
- Scikit-learn
- Bi-LSTM

Database

- MongoDB

Deployment

- Docker

Version Control

- Git
- GitHub

---

# System Architecture

User Camera

↓

MediaPipe Holistic

↓

Landmark Extraction

↓

Normalization

↓

Sequence Buffer

↓

Bi-LSTM

↓

Gesture Prediction

↓

Sentence Generation

↓

Emergency Classification

↓

FastAPI Backend

↓

WebSocket

↓

Operator Dashboard

↓

Operator Reply

↓

User Notification

---

# Major Modules

## User Application

- Login
- Camera
- Live Gesture Recognition
- Live Sentence
- Emergency Button
- Conversation History
- Settings

---

## Operator Dashboard

- Login
- Live Video
- Emergency Queue
- AI Prediction
- Confidence Score
- Reply Panel
- Chat History

---

## Backend

Authentication

API

WebSocket

MongoDB

Inference API

Sentence API

Emergency API

---

## AI

Dataset Loader

Landmark Extraction

Preprocessing

Sequence Buffer

Training

Inference

Sentence Generation

Emergency Classification

---

# Dataset

Primary

INCLUDE Dataset

Secondary

WLASL

Custom Dataset

Emergency Gestures

Medical Gestures

---

# Folder Structure

SignBridge/

apps/

user-app/

control-room/

server/

ai/

shared/

docs/

docker/

scripts/

tests/

---

# AI Pipeline

Camera

↓

MediaPipe Holistic

↓

Landmarks

↓

Normalization

↓

Bi-LSTM

↓

Intent Detection

↓

Sentence Generator

↓

Emergency Detector

↓

Backend

↓

Dashboard

---

# Emergency Workflow

User signs

HELP

↓

AI predicts

"I need immediate medical assistance."

↓

Emergency request created

↓

Operator notified

↓

Operator replies

↓

User receives message

---

# Future Features

GPS

112 Integration

Hospital Integration

Offline AI

Wearable Camera

Voice Input

Multilingual Output

---

# Development Roadmap

Sprint 1

Project Foundation

Sprint 2

Backend APIs

Sprint 3

Authentication

Sprint 4

WebSocket Communication

Sprint 5

MediaPipe Integration

Sprint 6

Dataset Preparation

Sprint 7

Bi-LSTM Training

Sprint 8

Inference Engine

Sprint 9

Sentence Generation

Sprint 10

Emergency Dashboard

Sprint 11

Testing

Sprint 12

Deployment

---

# Git Workflow

main

↓

develop

↓

feature branches

---

Commit after every completed feature.

---

# Coding Standards

One responsibility per file.

No duplicated logic.

Typed APIs.

Reusable components.

Clean Architecture.

SOLID Principles.

---

# Success Criteria

✓ Real-time Dynamic Gesture Recognition

✓ Sentence Generation

✓ Operator Dashboard

✓ Two-way Communication

✓ Emergency Workflow

✓ Professional UI

✓ Production-ready Code

---

# Research Contribution

Unlike traditional gesture recognition systems that stop after classifying gestures, SignBridge AI provides a complete emergency communication workflow integrating dynamic ISL recognition, intelligent sentence generation, operator-assisted verification, and real-time communication.
