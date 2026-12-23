import time
from concurrent.futures import ThreadPoolExecutor
import streamlit as st
import scraper
import memory

def save_turn_and_compact(memory_manager, active_memory, consolidated_memory, cold_storage, prompt, response, prompt_time, response_time,):
    prompt_embedding = memory_manager.vectorize_prompt(prompt)
    response_embedding = memory_manager.vectorize_finalResponse(response)

    if prompt_embedding is None or response_embedding is None:
        raise ValueError("Could not create embeddings for the conversation.")

    memory_manager.store_prompt_finalResponse(
        prompt,
        response,
        active_memory,
        prompt_embedding,
        response_embedding,
        prompt_time,
        response_time,
    )

    memory_manager.compress_memories(
        active_memory,
        cold_storage,
        consolidated_memory,
    )


@st.cache_resource
def getCollection():
    backend = scraper.backend_of_senkuai()
    memory_manager = memory.Memory()
    active_memory, consolidated_memory, cold_storage = memory_manager.get_mem_dbs()
    memory_worker = ThreadPoolExecutor(max_workers=1)

    return (
        backend.initialize_collection(),
        backend,
        memory_manager,
        active_memory,
        consolidated_memory,
        cold_storage,
        memory_worker,
    )


(
    collection,
    backend,
    memory_manager,
    active_memory,
    consolidated_memory,
    cold_storage,
    memory_worker,
) = getCollection()

if "memory_jobs" not in st.session_state:
    st.session_state.memory_jobs = []

pending_jobs = []
for job in st.session_state.memory_jobs:
    if job.done():
        error = job.exception()
        if error is not None:
            st.error(f"Background memory task failed: {error}")
    else:
        pending_jobs.append(job)

st.session_state.memory_jobs = pending_jobs

st.title("CONSTRUCT-00: SENKU.AI")
st.write("Welcome proxy.")

prompt = st.chat_input("whats your question: ")

if prompt:
    prompt_time = time.time()
    st.chat_message("user").write(prompt)

    context, results = backend.collect_prompt(collection, prompt)

    memory_context = memory_manager.retrieve_memories(
        prompt,
        active_memory,
        consolidated_memory,
    )

    final_response, _ = backend.make_response(
        context,
        results,
        prompt,
        memory_context,
    )

    if not final_response:
        st.error("Error returning response")
    else:
        response_time = time.time()
        st.chat_message("assistant").write(final_response)

        job = memory_worker.submit(
            save_turn_and_compact,
            memory_manager,
            active_memory,
            consolidated_memory,
            cold_storage,
            prompt,
            final_response,
            prompt_time,
            response_time,
        )
        st.session_state.memory_jobs.append(job)
    
