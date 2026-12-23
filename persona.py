import chromadb


class persona_ingest():
    def __init__(self):
        pass
    def get_db(self):
        client = chromadb.PersistentClient(path="./my_ai_db")
        personas = client.get_or_create_collection(name="persona_db")
        return personas
    def get_stl(self):
        pass
    def clean_stl(self):
        pass
    def embed_text(self):
        pass
    def chunk_text(self):
        pass
    def parse_srt(self):
        pass
    def filter_srt(self):
        pass
    def get_stimuli(self):
        pass

