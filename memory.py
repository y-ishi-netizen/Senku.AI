import chromadb
import time
from uuid import uuid4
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

    def store_prompt_finalResponse(self, prompt: str, finalResponse: str, engram, Vect_prompt, Vect_finalResponse) -> None:
        mem_id = uuid4().hex
        create_time = time.time()

        memories = [prompt, finalResponse]
        metadatas = [{"create_time": create_time, "mem_id": mem_id, "role": "prompt"},
         {"create_time": create_time, "mem_id": mem_id, "role": "response"}]

        engram.upsert(
            documents=memories,
            embeddings=[Vect_prompt[0], Vect_finalResponse[0]],
            ids=[f"mem_{mem_id}_{i}" for i in range(len(memories))],
            metadatas=metadatas
        )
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

    
    

