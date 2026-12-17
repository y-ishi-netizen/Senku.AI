import chromadb
import time
import ollama




class Memory:
    def get_mem_db(self):
        client = chromadb.PersistentClient(path="./my_ai_db")
        engram = client.get_or_create_collection(name="memory_db")
        return engram

    def vectorize_prompt(self, prompt: str):
        if not prompt:
            return None
        else:
            Vect_prompt = ollama.embed(
            model="mxbai-embed-large",
            input=prompt,
        )
        return Vect_prompt['embeddings']

    def store_prompt(self, prompt: str, engram):
        pass

    def vectorize_finalResponse(self, finalResponse: str):
        if not finalResponse:
            return None
        else:
            Vect_finalResponse = ollama.embed(
                model="mxbai-embed-large",
                input=finalResponse
            )
            return Vect_finalResponse['embeddings']

    def store_finalResponse(self, finalResponse: str, engram):
        pass
    def get_current_time():
        return time.ctime()
    

