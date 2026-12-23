import chromadb
from uuid import uuid4
import ollama

# Adjust your model names and thresholds as needed"

EMBED_MODEL = "mxbai-embed-large"
SUMMARY_MODEL = "qwen3.5:4b"
THRESHOLD = 10  
PROMPT = (
    "Please summarize this exchange while preserving its important details. "
    "Make sure to keep the summary concise and clear, highlighting the key points of the conversation. "
    "You should not add any new information or change the meaning of the original conversation."
)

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
            model=EMBED_MODEL,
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
                model=EMBED_MODEL,
                input=finalResponse
            )
        return Vect_finalResponse['embeddings']
        
    def compress_memories(self, memory_db, cold_storage_db, consolidated_memory_db) -> None: # i want to be able to talk to this chatbot for a while at peak preformance so this is the best way to preserve the speed of the chatbot function.
        mem_count = memory_db.count() // 2  # deviding by 2 bc each memory has a prompt and response

        if mem_count >= THRESHOLD:  # if there are more than 10 memories i will compress to save on lag and space
            memories = memory_db.get(include=["documents", "metadatas"])
            active_memories = {}

            for mem_id, mem_data, metadata in zip(
                memories["ids"],
                memories["documents"],
                memories["metadatas"]):
                
                turn_id = metadata["mem_id"]

                if turn_id not in active_memories:
                    active_memories[turn_id] = {}

                active_memories[turn_id][metadata["type"]] = {
                    "id": mem_id,
                    "text": mem_data,
                    "metadata": metadata,
                }

                pair = active_memories[turn_id]

                if "prompt" in pair and "response" in pair:
                    prompt = pair["prompt"]
                    response = pair["response"]

                    # I wanted to create a cold storage for the memories so i can go back and look at them
                    cold_storage_db.upsert(
                        ids=[prompt["id"], response["id"]],
                        documents=[prompt["text"], response["text"]],
                        metadatas=[prompt["metadata"], response["metadata"]],
                    )

                    summarized_text = ollama.chat(
                        model="SUMMARY_MODEL",
                        messages=[
                            {
                                "role": "system",
                                "content": (PROMPT),
                            },
                            {
                                "role": "user",
                                "content": (
                                    f"User: {prompt['text']}\n"
                                    f"Assistant: {response['text']}"
                                ),
                            },
                        ],
                    )
                    summary = summarized_text["message"]["content"]

                    embedding = ollama.embed(
                        model="mxbai-embed-large",
                        input=summary,
                    )["embeddings"][0]

                    consolidated_memory_db.upsert(
                        ids=[f"summary_{turn_id}"],
                        documents=[summary],
                        embeddings=[embedding],
                        metadatas=[{"mem_id": turn_id, "type": "summary"}],
                    )


                    memory_db.delete(ids=[prompt["id"], response["id"]])
                    del active_memories[turn_id]

    def retrieve_memories(self, query, memory_db, consolidated_memory_db) -> str:
        if not query:
            return ""

        query_embedding = ollama.embed(
            model=EMBED_MODEL,
            input=query,
        )["embeddings"][0]

        retrieved = []
        used_turn_ids = set()

        if memory_db.count() > 0:
            results = memory_db.query(
                query_embeddings=[query_embedding],
                n_results=min(2, memory_db.count()),
                include=["metadatas"],
            )

            for metadata in results["metadatas"][0]:
                turn_id = metadata["mem_id"]

                if turn_id in used_turn_ids:
                    continue

                pair_results = memory_db.get(
                    where={"mem_id": turn_id},
                    include=["documents", "metadatas"],
                )

                pair = {}
                for text, pair_metadata in zip(
                    pair_results["documents"],
                    pair_results["metadatas"],
                ):
                    pair[pair_metadata["type"]] = text

                if "prompt" in pair and "response" in pair:
                    used_turn_ids.add(turn_id)
                    retrieved.append(
                        f"User: {pair['prompt']}\nAssistant: {pair['response']}"
                    )

        if consolidated_memory_db.count() > 0:
            summary_results = consolidated_memory_db.query(
                query_embeddings=[query_embedding],
                n_results=min(3, consolidated_memory_db.count()),
                include=["documents", "metadatas"],
            )

            for summary, metadata in zip(
                summary_results["documents"][0],
                summary_results["metadatas"][0],
            ):
                if metadata["mem_id"] not in used_turn_ids:
                    retrieved.append(summary)

        return "\n\n".join(retrieved)
                