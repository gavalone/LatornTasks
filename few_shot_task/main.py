import os
from dotenv import load_dotenv
import yaml
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_community.vectorstores import Chroma
from langchain_openai import  ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()
MODEL = os.getenv("OPENAI_API_MODEL")
llm = ChatOpenAI(model=MODEL, temperature=0)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
example_prompt = PromptTemplate.from_template("Вопрос пользователя: {question}\nОтвет модели: {answer}")

with open("yaml/few_shots.yaml", "r", encoding="utf-8") as f:
    data = yaml.safe_load(f)

examples = data["prompts"]["examples"]

example_selector = SemanticSimilarityExampleSelector.from_examples(
    examples=examples,
    embeddings=embeddings,
    vectorstore_cls=Chroma,
    input_keys=["question"],
    k=2
)

prompt = FewShotPromptTemplate(
    example_selector=example_selector,
    example_prompt=example_prompt,
    prefix="Отвечай сжато и доступным языком. Сначала  объясни, каким инструментом можно решить вопрос, как он работает, приведи пример кода с решением приведенного вопроса и пояснение кода, как в примерах:",
    suffix="Вопрос пользователя: {question}\nОтвет модели:",
    input_variables=["question"]
)

question = input("Введите вопрос:")
formatted_prompt = prompt.format(question=question)
response = llm.invoke(formatted_prompt)

print(response.content)

