# --- common ---
def display(obj):
    print(obj.to_string() if hasattr(obj, "to_string") else obj, flush=True)
