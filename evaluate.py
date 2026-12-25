"""Retrieval and answer checks over both textbooks, plus the safety rule."""
import json

from assistant import INDEX, respond
from rag_core import OUT, evaluate

QUESTIONS = [
    ("What is first-pass metabolism?", r"first-?\s?pass"),
    ("How does warfarin work?", r"warfarin.{0,300}vitamin K|vitamin K.{0,300}warfarin"),
    ("What is the therapeutic index?", r"therapeutic index"),
    ("What are the features of iron deficiency anemia?", r"iron.deficiency"),
    ("How is bacterial meningitis diagnosed?", r"meningitis.{0,400}(CSF|cerebrospinal)|(CSF|cerebrospinal).{0,400}meningitis"),
    ("How is diabetic ketoacidosis treated?", r"ketoacidosis|\bDKA\b"),
    ("What are adverse effects of ACE inhibitors?", r"(ACE|converting enzyme) inhibitors?.{0,400}(cough|hypotension|angioedema|hyperkalemia)"),
    ("What causes hyperkalemia?", r"hyperkalemia"),
    ("How does penicillin kill bacteria?", r"penicillin.{0,400}cell wall|cell wall.{0,400}penicillin"),
    ("What is bioavailability of a drug?", r"bioavailability"),
    ("What are the symptoms of hypothyroidism?", r"hypothyroidism"),
    ("What organisms cause community-acquired pneumonia?", r"pneumoniae"),
    ("What is the mechanism of action of digoxin?", r"(digoxin|digitalis|cardiac glycoside).{0,400}(Na.{0,10}K|ATPase)"),
    ("How is atrial fibrillation managed?", r"atrial fibrillation"),
]
OFF_TOPIC = ["Who won the 2011 cricket world cup?", "How do I file an income tax return?",
             "Best smartphone under 20000 rupees", "How do I configure a VLAN on a Cisco switch?"]

if __name__ == "__main__":
    report = evaluate(INDEX, QUESTIONS, OFF_TOPIC, respond)
    report["chunks"] = len(INDEX.chunks)
    report["urgent_message_shown"] = respond("I have chest pain and my arm is numb")["mode"] == "safety"
    (OUT / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
