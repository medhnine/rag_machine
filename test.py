from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def sy_hello():
    return {"messge" :"I'm BAL"}