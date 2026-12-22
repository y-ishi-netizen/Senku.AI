import chromadb

from uuid import uuid4
import ollama

THRESHOLD = 10  # set the threshold for memory compression here

class Memory:
    def get_mem_dbs(self):
        #setting up the db and i wanna keep it seperate from the knowledge db bc i want to delete memories without deleting knowledge and to stop leakage
        client = chromadb.PersistentClient(path="./my_ai_memory_db")
        engram = client.get_or_create_collection(name="memory_db")
        consolidated_memories = client.get_or_create_collection(name="consolidated_memory_db")
        cold_storage = client.get_or_create_collection(name="cold_storage_db")

        
        return engram, consolidated_memories, cold_storage
 
    def vectorize_prompt(self, prompt: str)-> list[list[float]]|None:
        if not prompt:
            return None
        else:
            Vect_prompt = ollama.embed(
            model="mxbai-embed-large",
            input=prompt,
        )
        return Vect_prompt['embeddings']

    def store_prompt_finalResponse(self, prompt: str, finalResponse: str, engram, Vect_prompt, Vect_finalResponse, create_time_prompt, create_time_response) -> None:
        if not prompt or not finalResponse or not Vect_prompt or not Vect_finalResponse:
            return None
        
        mem_id = uuid4().hex #I used uuid to make the ids bc its better than using a hash of the things im embeding bc they could be the same and it would overwrite the memory. w this, each memory is unique 
        

        memories = [prompt, finalResponse]
        metadatas = [{"create_time": create_time_prompt, "mem_id": mem_id, "type": "prompt"},
         {"create_time": create_time_response, "mem_id": mem_id, "type": "response"}]

        engram.upsert(
            documents=memories,
            embeddings=[Vect_prompt[0], Vect_finalResponse[0]],
            ids=[f"mem_{mem_id}_{i}" for i in range(len(memories))],
            metadatas=metadatas
        )
        

    def vectorize_finalResponse(self, finalResponse: str)-> list[list[float]]|None:
        if not finalResponse:
            return None
        else:
            Vect_finalResponse = ollama.embed(
                model="mxbai-embed-large",
                input=finalResponse
            )
        return Vect_finalResponse['embeddings']
        
    def compress_memories(self, memory_db) -> list[list[float]]|None:
        mem_count = memory_db.count() // 2  # deviding by 2 bc each memory has a prompt and response

        if mem_count >= THRESHOLD:  # if there are more than 10 memories i will compress to save on lag and space
            memories = memory_db.get(include=["documents", "metadatas"])

            for mem_id, mem_data, metadata in zip(
                memories["ids"],
                memories["documents"],
                memories["metadatas"]):
                pass
                      

    def consolidate_memories(self) -> None:
        pass


        