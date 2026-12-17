import chromadb
import time
from uuid import uuid4
import ollama

class Memory:
    def get_mem_db(self):
        #setting up the db and i wanna keep it seperate from the knowledge db bc i want to delete memories without deleting knowledge and to stop leakage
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
        mem_id = uuid4().hex #I used uuid to make the ids bc its better than using a hash of the things im embeding bc they could be the same and it would overwrite the memory. w this, each memory is unique 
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

    
    

