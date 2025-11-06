# Mini RAG System - Educational Project 🧠

A comprehensive educational project demonstrating how to build a complete **Retrieval-Augmented Generation (RAG)** system from scratch using modern NLP techniques and transformer models.

## 📋 Overview

This project implements a fully functional RAG pipeline that combines semantic search with question-answering capabilities. The system retrieves relevant context from a knowledge base using embeddings and then generates precise answers using a pre-trained QA model.

**RAG (Retrieval-Augmented Generation)** is a powerful AI technique that enhances language models by:
1. **Retrieving** relevant information from a knowledge base
2. **Augmenting** the query with retrieved context
3. **Generating** accurate answers based on the combined information

This approach is widely used in chatbots, search engines, customer support systems, and knowledge management applications.

## 🏗️ System Architecture

The Mini RAG System consists of three main components:

### 1. **Retriever** 🔍
- **Model**: `all-MiniLM-L6-v2` (Sentence Transformer)
- **Function**: Converts text into dense vector embeddings
- **Process**: 
  - Encodes the knowledge base into embeddings
  - Encodes user queries into embeddings
  - Uses cosine similarity to find the most relevant document

### 2. **Generator** ✍️
- **Model**: `distilbert-base-cased-distilled-squad` (Question Answering)
- **Function**: Extracts precise answers from retrieved context
- **Process**:
  - Takes the question and retrieved context as input
  - Identifies the exact answer span within the context
  - Returns the answer with a confidence score

### 3. **Assessment Framework** 📊
- **Function**: Self-testing and evaluation system
- **Metrics**:
  - **Retrieval Accuracy**: Validates correct document retrieval
  - **Generation Accuracy**: Validates correct answer extraction
- **Output**: Detailed performance reports with scores

## 🚀 Getting Started

### Prerequisites

- Python 3.7 or higher
- pip package manager
- (Optional) Google Colab account for cloud execution

### Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd mini-rag-system-project
```

2. **Install required dependencies**:
```bash
pip install sentence-transformers transformers torch
```

### Required Libraries

- **sentence-transformers**: For semantic embeddings and similarity search
- **transformers**: For the question-answering model
- **torch**: PyTorch framework for deep learning models

## 💻 Usage

### Running the Notebook

1. **Open the Jupyter notebook**:
```bash
jupyter notebook Momin_Model_3_Section_1_Homework.ipynb
```

Or upload to **Google Colab** for cloud execution.

2. **Execute cells sequentially**:
   - Install dependencies
   - Load the retriever model and knowledge base
   - Load the generator model
   - Run the RAG assessment

### Basic Example

```python
# Import libraries
from sentence_transformers import SentenceTransformer, util
from transformers import pipeline

# Load models
retriever_model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline('question-answering', model='distilbert-base-cased-distilled-squad')

# Create knowledge base
knowledge_base = [
    "The capital of France is Paris, a city famous for the Eiffel Tower and the Louvre museum.",
    "The Amazon rainforest is the world's largest tropical rainforest, known for its incredible biodiversity.",
    "Mount Everest is the highest mountain on Earth, located in the Himalayas.",
    "The Great Wall of China is a series of fortifications stretching over 13,000 miles.",
    "Photosynthesis is the process used by plants to convert light energy into chemical energy."
]

# Encode knowledge base
knowledge_embeddings = retriever_model.encode(knowledge_base, convert_to_tensor=True)

# Query the system
question = "What is the highest mountain?"
question_embedding = retriever_model.encode(question, convert_to_tensor=True)

# Retrieve relevant context
similarities = util.cos_sim(question_embedding, knowledge_embeddings)
best_match_idx = similarities.argmax()
context = knowledge_base[best_match_idx]

# Generate answer
result = generator(question=question, context=context)
print(f"Answer: {result['answer']}")
```

## 📁 Project Structure

### Notebook Sections

1. **Installation & Setup**
   - Dependency installation
   - Library imports

2. **Part 1: The Retriever**
   - Load embedding model
   - Create knowledge base
   - Encode documents into embeddings
   - Implement similarity search

3. **Part 2: The Generator**
   - Load question-answering model
   - Configure QA pipeline

4. **Part 3: Testing the RAG System**
   - Implement assessment function
   - Run automated tests
   - Display results and scores

5. **Student Tasks**
   - Task 1: Execute and understand the system
   - Task 2: Add new questions to existing knowledge
   - Task 3: Extend the knowledge base with new facts

## 🎯 Student Tasks

### Task 1: Execute and Understand ✅
- Run all cells and observe the output
- Analyze the self-assessment results
- Understand how retrieval and generation work together
- **Expected Score**: 6/6

### Task 2: Add New Questions 🔄
- Test the system with additional questions about existing knowledge
- Validate retrieval and generation accuracy
- **Expected Score**: 8/8

### Task 3: Extend Knowledge Base 🌟
- Add new facts to the knowledge base
- Re-encode the updated knowledge
- Test with questions about the new information
- **Expected Score**: 10/10

## 📊 Performance Results

The system achieves perfect scores across all tasks:

| Task | Description | Score |
|------|-------------|-------|
| Task 1 | Base system with 5 knowledge facts | 6/6 (100%) |
| Task 2 | Extended with 2 additional questions | 8/8 (100%) |
| Task 3 | Expanded knowledge base with 5 new facts | 10/10 (100%) |

### Sample Questions & Answers

- **Q**: "What is the highest mountain?"  
  **A**: Mount Everest ✅

- **Q**: "Which city is home to the Louvre museum?"  
  **A**: Paris ✅

- **Q**: "Which ocean is the largest on Earth?"  
  **A**: Pacific Ocean ✅

## 🛠️ Technologies Used

### Models
- **all-MiniLM-L6-v2**: Lightweight sentence transformer for embeddings (384 dimensions)
- **distilbert-base-cased-distilled-squad**: Distilled BERT model fine-tuned on SQuAD dataset

### Frameworks & Libraries
- **Sentence Transformers**: State-of-the-art sentence embeddings
- **Hugging Face Transformers**: Pre-trained NLP models
- **PyTorch**: Deep learning framework
- **NumPy**: Numerical computations

### Techniques
- **Semantic Search**: Using cosine similarity on dense embeddings
- **Extractive QA**: Identifying answer spans in context
- **Transfer Learning**: Leveraging pre-trained models

## 🎓 Learning Objectives

By completing this project, students will:

1. ✅ Understand the RAG architecture and its components
2. ✅ Learn how to use sentence transformers for semantic search
3. ✅ Implement question-answering with pre-trained models
4. ✅ Build an end-to-end NLP pipeline
5. ✅ Evaluate system performance with automated testing
6. ✅ Extend and customize knowledge bases
7. ✅ Apply embeddings for similarity-based retrieval

## 🔧 Customization

### Adding Custom Knowledge

```python
# Extend the knowledge base
knowledge_base.append("Your new fact here.")

# Re-encode the knowledge base
knowledge_embeddings = retriever_model.encode(knowledge_base, convert_to_tensor=True)
```

### Using Different Models

```python
# Try different embedding models
retriever_model = SentenceTransformer('paraphrase-MiniLM-L6-v2')

# Try different QA models
generator = pipeline('question-answering', model='bert-large-uncased-whole-word-masking-finetuned-squad')
```

## 📝 Notes

- The system works best with factual questions that have clear answers in the knowledge base
- Retrieval accuracy depends on semantic similarity between questions and documents
- Generation quality depends on the QA model's ability to extract relevant spans
- For production use, consider scaling with vector databases (e.g., Pinecone, Weaviate, FAISS)

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different models
- Add more sophisticated retrieval methods
- Implement re-ranking mechanisms
- Extend the knowledge base
- Improve the assessment framework

## 📄 License

This project is created for educational purposes.

## 🙏 Acknowledgments

- **Hugging Face** for providing pre-trained models
- **Sentence Transformers** library for easy-to-use embeddings
- **SQuAD Dataset** for training the QA model

---

**Happy Learning! 🎉**

For questions or feedback, please open an issue or reach out to the course instructor.

