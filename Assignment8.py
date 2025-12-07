import os
import random
from mimetypes import guess_type

from google import genai
from google.genai import types
from google.genai.errors import ClientError

# ---- Gemini client ----

client = genai.Client()

TEXT_MODEL = "gemini-2.5-flash"
IMAGE_MODEL = "gemini-2.5-flash-image"


CUSTOM_JOKES: list[str] = []


# ---- Tools: 5 simple joke helpers ----

def knock_knock() -> str:
    # Returns a short knock knock joke
    jokes = [
        "Knock knock.\nWho’s there?\nLettuce.\nLettuce who?\nLettuce in, it’s cold out here!",
        "Knock knock.\nWho’s there?\nTank.\nTank who?\nYou’re welcome.",
        "Knock knock.\nWho’s there?\nCanoe.\nCanoe who?\nCanoe help me with my homework?"
    ]
    return random.choice(jokes)


def yo_mama_nice() -> str:
    # Returns a yo mama joke
    jokes = [
        "Yo mama is so kind, even error messages apologize to her first.",
        "Yo mama is so smart, Gemini asks *her* for hints.",
        "Yo mama is so patient, she read the whole syllabus *twice*."
    ]
    return random.choice(jokes)


def random_nonsense() -> str:
    # Returns a randome nonsense joke
    jokes = [
        "I put my root beer in a square glass. Now it’s just beer.",
        "My code never crashes. It just randomly explores alternative realities.",
        "I tried to catch fog yesterday. Mist again."
    ]
    return random.choice(jokes)


def save_joke(setup: str, punchline: str) -> str:
    # Save a custom joke provided by the user
    joke = f"{setup}\n{punchline}"
    CUSTOM_JOKES.append(joke)
    return f"Nice one! I saved your joke as #{len(CUSTOM_JOKES)}."


def list_saved_jokes() -> str:
    # List all custom jokes saved in this session
    if not CUSTOM_JOKES:
        return "No custom jokes saved yet. Use the save_joke tool first."
    lines = [f"{i+1}. {j}" for i, j in enumerate(CUSTOM_JOKES)]
    return "Your saved jokes:\n" + "\n\n".join(lines)


TOOLS = [knock_knock, yo_mama_nice, random_nonsense, save_joke, list_saved_jokes]


# ---- Image query: reason about an image ----

def analyze_image(path: str) -> None:
    if not os.path.exists(path):
        print(f"[error] File not found: {path}")
        return

    mime = guess_type(path)[0] or "image/jpeg"
    with open(path, "rb") as f:
        data = f.read()

    img_part = types.Part.from_bytes(data=data, mime_type=mime)
    prompt = (
        "Look at this image and describe it in a funny, light-hearted way "
        "in 3–4 sentences."
    )

    resp = client.models.generate_content(
        model=TEXT_MODEL,
        contents=[prompt, img_part],
    )
    print("\n[Image analysis]\n" + resp.text + "\n")


# ---- Image creation: make a silly meme/poster ----

def create_funny_image(prompt: str, out_file: str = "joke_image.png") -> None:
    try:
        resp = client.models.generate_content(
            model=IMAGE_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(aspect_ratio="1:1"),
            ),
        )
    except ClientError as e:
        # Incase we run out of quota
        print("\n[image error]")
        print("Could not generate image (likely quota / billing issue):")
        print(str(e).splitlines()[0])
        print("Your code path still works; the API just refused the request.\n")
        return

    saved = False
    for part in resp.parts:
        if part.inline_data:
            img = part.as_image()
            img.save(out_file)
            saved = True
            break

    if saved:
        print(f"\n[image saved] Wrote funny image to: {out_file}\n")
    else:
        print("\n[image error] No image data returned by the model.\n")


# ---- Core chat using tools ----

def chat():
    print("JokeBuddy – type 'exit' to quit.")
    print("Commands:")
    print("  /image_query <path>   → describe an image in a funny way")
    print("  /image_create <text>  → generate a silly image")
    print()

    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            return

        if not user:
            continue
        if user.lower() == "exit":
            print("Bye!")
            return

        # special commands
        if user.startswith("/image_query"):
            path = user[len("/image_query"):].strip()
            if not path:
                path = input("Image path: ").strip()
            analyze_image(path)
            continue

        if user.startswith("/image_create"):
            prompt = user[len("/image_create"):].strip() or "a goofy cartoon banana telling a joke"
            create_funny_image(prompt)
            continue

        # normal text: let Gemini choose which joke tools to call
        resp = client.models.generate_content(
            model=TEXT_MODEL,
            contents=user,
            config=types.GenerateContentConfig(tools=TOOLS),
        )
        print("JokeBuddy:", resp.text)


if __name__ == "__main__":
    chat()
