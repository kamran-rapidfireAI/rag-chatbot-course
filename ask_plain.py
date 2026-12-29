from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-6-luna")
question = input("Question: ")
print(model.invoke(question).text)
