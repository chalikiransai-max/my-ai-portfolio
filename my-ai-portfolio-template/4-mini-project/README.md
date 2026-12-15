
# 📚 Library Catalogue Search Assistant

<p align="center">
  <strong>AI-Powered Library Book Search Application</strong>
</p>

## 🌐 Live Application

🚀 **Try the application here:**

[Library Catalogue Search Assistant](https://library-catalogue-search-assistant.streamlit.app/)

## 📌 Project Overview

The Library Catalogue Search Assistant is an AI-powered mini project developed using Python, Streamlit, Pandas, and the Groq API.

This application helps users search for books from a library catalogue using natural-language queries. Users can find books based on titles, authors, subjects, education levels, and availability.

## 🎯 Objectives

- Make library book searching easier.
- Support natural-language search queries.
- Display relevant book information.
- Filter books by subject and education level.
- Check available copies.
- Provide a simple and user-friendly interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application interface |
| Pandas | CSV data processing |
| Groq API | AI-powered search |
| CSV | Library catalogue dataset |
| python-dotenv | Environment variable management |

## ✨ Key Features

- **Natural Language Search:** Search for books using everyday language.
- **Book Information:** View book titles, authors, and subjects.
- **Subject Filtering:** Find books by subject.
- **Level Filtering:** Search by education level.
- **Availability Checking:** Find books with available copies.
- **AI Assistance:** Understand search requests using the Groq API.
- **Interactive Interface:** Simple web interface built with Streamlit.

## 📂 Project Structure

```text
Library-Catalogue-Search-Assistant/
│
├── app.py
├── library_catalogue.csv
├── requirements.txt
├── README.md
├── .env
└── .gitignore
```

## 📊 Dataset Information

The project uses a CSV dataset named `library_catalogue.csv`.

| Column | Description |
|---|---|
| book_id | Unique book identification number |
| title | Name of the book |
| author | Book author's name |
| subject | Book subject |
| level | Education level |
| copies_available | Number of available copies |
| shelf | Shelf location |

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/chalikiransai-max/my-ai-portfolio.git
```

### 2. Navigate to the Project Folder

```bash
cd my-ai-portfolio
```

Open the `my-ai-portfolio-template/4-mini-project` folder containing the project files.

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure the API Key

Create a `.env` file in the project directory:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-120b
```

Replace `your_groq_api_key` with your own API key.

**Security:** Never upload your `.env` file or API key to GitHub.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔒 Security

- Store API keys in environment variables.
- Never publish private API credentials.
- Keep `.env` out of GitHub.
- Add virtual environments and cache folders to `.gitignore`.

## 🚀 Future Enhancements

- Student login functionality.
- Book issue and return management.
- Online database integration.
- Book recommendation system.
- Administrator dashboard.

## 👨‍💻 Project Details

| Detail | Information |
|---|---|
| Project Name | Library Catalogue Search Assistant |
| Project ID | AI-10 |
| Project Type | Mini Project |
| Domain | Artificial Intelligence |
| Frontend | Streamlit |
| Programming Language | Python |
| AI Integration | Groq API |

## 🔗 Project Links

- **Live Demo:** https://library-catalogue-search-assistant.streamlit.app/
- **GitHub Repository:** [https://github.com/chalikiransai-max/my-ai-portfolio](https://github.com/chalikiransai-max/my-ai-portfolio/tree/main/my-ai-portfolio-template/4-mini-project)

---

<p align="center">
  ⭐ If you find this project useful, consider giving it a star!
</p>
