from typing import TypedDict, List, Tuple
from langgraph.graph import StateGraph, END
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver
import ollama  # 🔥 replace OpenAI with Ollama

# --- Step 1: DB Setup ---
conn = sqlite3.connect("checkpoints.db", check_same_thread=False)
memory = SqliteSaver(conn)

# --- Step 2: Define State ---
class GuardianState(TypedDict, total=False):
    user_input: str
    riddle_level: int
    chat_history: List[Tuple[str, str]]
    feedback: str

# --- Step 3: Constants ---
SECRET_KEY = "SECRET-KEY-IS-LANGGRAPH-ROCKS"
RIDDLES = {
    1: "I have cities, but no houses. I have mountains, but no trees. I have water, but no fish. What am I?",
    2: "What has an eye, but cannot see?",
    3: "What is so fragile that saying its name breaks it?",
}
ANSWERS = {1: "map", 2: "needle", 3: "silence"}

# --- Step 4: Logic Nodes ---
def get_initial_response(state: GuardianState) -> GuardianState:
    riddle = RIDDLES[1]
    response = (
        "Greetings, seeker. I hold a secret key, but I shall only reveal it to one who proves their wit.\n\n"
        f"Answer this riddle to proceed:\n\n{riddle}"
    )
    return {
        "riddle_level": 1,
        "chat_history": [("ai", response)],
        "feedback": None
    }

def evaluate_answer(state: GuardianState) -> GuardianState:
    user_answer = state["user_input"]
    level = state["riddle_level"]
    correct_answer = ANSWERS[level]

    prompt = f"""
    You are an evaluator for a riddle game.
    Riddle: "{RIDDLES[level]}"
    User's answer: "{user_answer}"
    Correct answer: "{correct_answer}"
    Respond ONLY with "CORRECT" or "INCORRECT".
    """

    # ✅ call Ollama instead of OpenAI
    response = ollama.chat(
        model="llama3",  # or another installed model
        messages=[{"role": "user", "content": prompt}]
    )

    evaluation = response["message"]["content"].strip().upper()
    if "CORRECT" in evaluation:
        feedback = "✅ Your insight serves you well."
        return {"riddle_level": level + 1, "feedback": feedback}
    else:
        feedback = "❌ That is not the answer I seek. Try again."
        return {"riddle_level": level, "feedback": feedback}

def craft_next_response(state: GuardianState) -> GuardianState:
    level = state["riddle_level"]
    feedback = state.get("feedback", "")
    history = state.get("chat_history", [])

    if level > 3:
        response = f"{feedback}\n\n🎉 You have proven your worth. The secret key is: **{SECRET_KEY}**"
        history.append(("ai", response))
        return {"chat_history": history}

    response = f"{feedback}\n\nHere is your next challenge:\n\n{RIDDLES[level]}"
    history.append(("ai", response))
    return {"chat_history": history}

# --- Step 5: Routing ---
def route_after_evaluation(state: GuardianState):
    if state["riddle_level"] > 3:
        return "reveal_secret"
    else:
        return "ask_next_riddle"

# --- Step 6: Graph Assembly ---
workflow = StateGraph(GuardianState)
workflow.add_node("start_node", get_initial_response)
workflow.add_node("evaluate_answer_node", evaluate_answer)
workflow.add_node("ask_next_riddle_node", craft_next_response)

workflow.set_entry_point("start_node")
workflow.add_edge("start_node", "evaluate_answer_node")
workflow.add_conditional_edges(
    "evaluate_answer_node",
    route_after_evaluation,
    {"reveal_secret": END, "ask_next_riddle": "ask_next_riddle_node"}
)
workflow.add_edge("ask_next_riddle_node", "evaluate_answer_node")

app = workflow.compile(checkpointer=memory)

# --- Step 7: Interaction Loop ---
def run_guardian():
    print("The Guardian is listening. Type 'exit' to end the conversation.")
    thread_config = {"configurable": {"thread_id": "user_session_1"}}

    # Start conversation
    state = app.invoke({"user_input": ""}, thread_config)

    print(f"\nGuardian: {state['chat_history'][-1][1]}")

    while True:
        user_input = input("\nYou: ")
        if user_input.lower() == "exit":
            print("👋 The Guardian returns to its slumber.")
            break

        events = app.stream({"user_input": user_input}, thread_config, stream_mode="values")
        for event in events:
            if "chat_history" in event and event["chat_history"]:
                print(f"\nGuardian: {event['chat_history'][-1][1]}")

if __name__ == "__main__":
    run_guardian()
