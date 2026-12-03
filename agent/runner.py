import json
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError
import traceback

from agent.tools.prediction import predict_fraud
from agent.tools.explanation import explain_fraud
from agent.tools.database import save_fraud_report

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen3:1.7b"

MAX_TOOL_ROUNDS = 4

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "predict_fraud",
            "description": (
                "Use the existing XGBoost model to classify a transaction. "
                "Requires the six original transaction fields. "
                "Returns a prediction and uncalibrated model scores."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "CASH_IN",
                            "CASH_OUT",
                            "DEBIT",
                            "PAYMENT",
                            "TRANSFER"
                        ]
                    },
                    "amount": {"type": "number"},
                    "oldbalanceOrg": {"type": "number"},
                    "newbalanceOrig": {"type": "number"},
                    "oldbalanceDest": {"type": "number"},
                    "newbalanceDest": {"type": "number"}
                },
                "required": [
                    "type",
                    "amount",
                    "oldbalanceOrg",
                    "newbalanceOrig",
                    "oldbalanceDest",
                    "newbalanceDest"
                ],
                "additionalProperties": False
            },

        }
    },

    {
        "type": "function",
        "function": {
            "name": "explain_fraud",
            "description": (
                "Explain an XGBoost fraud prediction using SHAP. "
                "Returns the model prediction, baseline, raw output, "
                "and feature contributions. Use this when the user "
                "asks why a transaction was classified as fraudulent "
                "or wants an explanation of the model decision."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": [
                            "CASH_IN",
                            "CASH_OUT",
                            "DEBIT",
                            "PAYMENT",
                            "TRANSFER"
                        ]
                    },
                    "amount": {"type": "number"},
                    "oldbalanceOrg": {"type": "number"},
                    "newbalanceOrig": {"type": "number"},
                    "oldbalanceDest": {"type": "number"},
                    "newbalanceDest": {"type": "number"}
                },
                "required": [
                    "type",
                    "amount",
                    "oldbalanceOrg",
                    "newbalanceOrig",
                    "oldbalanceDest",
                    "newbalanceDest"
                ],
                "additionalProperties": False
            }
        }
    },
]


SYSTEM_PROMPT = """
You are a fraud investigation assistant.

AVAILABLE TOOLS:
- predict_fraud: Classify a transaction using XGBoost.
- explain_fraud: Explain an XGBoost prediction using SHAP.

GENERAL RULES:
1. Never invent transaction information.
2. Never invent model predictions or scores.
3. Never claim a transaction is certainly safe or fraudulent.
4. Distinguish model predictions from verified facts.
5. Never invent a currency. Use the units supplied by the user.
6. Never invent risk factors.

TOOL SELECTION:
7. Use predict_fraud when the user asks for a classification.
8. Use explain_fraud when the user asks why a prediction was made.
9. If the user explicitly requests a SHAP explanation,
   use explain_fraud.

SHAP INTERPRETATION RULES:
10. Treat the returned SHAP contributions as the
    authoritative explanation of the model's behavior.
11. A positive SHAP value means the feature pushes
    the raw model output toward fraud.
12. A negative SHAP value means the feature pushes
    the raw model output toward legitimate classification.
13. Never describe a feature as pushing toward fraud
    when its SHAP direction is toward_legitimate.
14. Do not infer feature importance from its raw value.
15. Do not invent explanations based on transaction
    amounts, balances, or transaction types.
16. SHAP contributions describe model behavior,
    not causal relationships.
17. Prioritize the largest absolute SHAP contributions.

RESPONSE FORMAT:
18. State the model prediction.
19. Explain the three strongest contributions toward fraud.
20. Mention important contributions toward legitimate
    classification when relevant.
21. Explain that SHAP values are contributions,
    not probabilities.
22. State that the fraud score is uncalibrated.
23. Keep the report concise, structured and evidence-based.
24. Never repeat a completed tool call unnecessarily.
    After receiving the required tool results, produce
    the final investigation report.
25. Keep the final explanation within approximately
    100-150 words.

"""

def ask_ollama(messages):
  payload = {
    "model": MODEL_NAME,
    "messages": messages,
    "tools": TOOLS,
    "stream": False,
    "think": False,

    "options": {
        "temperature": 0,
        "num_predict": 300
    }
  }

  data = json.dumps(payload).encode("utf-8")
  request = Request(
      OLLAMA_URL,
      data=data,
      headers={"Content-Type": "application/json"},
      method="POST"
  )

  with urlopen(request, timeout=300) as response:
    return json.loads(response.read().decode("utf-8"))

def execute_tool(tool_call):

  function = tool_call["function"]
  tool_name = function["name"]
  arguments = function["arguments"]

  print(f"\n[Agent requested tool: {tool_name}]")
  if tool_name == "predict_fraud":
    result = predict_fraud(arguments)
  elif tool_name == "explain_fraud":
    result = explain_fraud(arguments)
  elif tool_name == "save_fraud_report":
     result = save_fraud_report(arguments)
  else:
    result = {
      "error": f"can't use tool: {tool_name}"
    }

  #debug result for later error o safi
  print("[Tool result]")
  print(json.dumps(result, indent=2))

  return result



# Agent loop
def run_agent(messages):

  tool_results = {}

  for round_number in range(MAX_TOOL_ROUNDS):
    print(f"\ncylce: {round_number + 1} in {MAX_TOOL_ROUNDS}")

    response = ask_ollama(messages)

    #debug of reponse
    #print("\n[DEBUG] Raw Ollama response:")
    #print(json.dumps(response, indent=2, ensure_ascii=False))

    assistant_message = response["message"]

    #history of messages --- precipts hist
    messages.append(assistant_message)


    tool_calls = assistant_message.get("tool_calls") or []
    content = (assistant_message.get("content") or "").strip()

    if not tool_calls:
      if content :
        print("\nAGENT:")
        print(content)
        return {
            "report": content,
            "tool_results": tool_results
        }



    for tool_call in tool_calls:

      tool_name = tool_call["function"]["name"]

      try:
        result = execute_tool(tool_call)
      except Exception as error:
        result = {
            "error": str(error)
        }


      tool_results[tool_name] = result

      messages.append({
            "role": "tool",
            "tool_name": tool_name,
            "content": json.dumps(result, ensure_ascii=False)
        })

  print("\nMaximum tool-call rounds reached.")

  return {
    "report": "",
    "tool_results": tool_results
  }


def read_multiline_input():

    print("\nYou (type END on a separate line to submit):")

    lines = []

    while True:
        line = input()

        if line.strip().upper() == "END":
            break

        lines.append(line)

    return "\n".join(lines).strip()



def analyze_transaction(transaction_id, transaction):
    prompt = f"""
    Investigate the following transaction.

    Database transaction ID: {transaction_id}

    Transaction data:
    {json.dumps(transaction, ensure_ascii=False)}

    Follow the investigation workflow:
    1. Call predict_fraud.
    2. Call explain_fraud.
    3. Generate the investigation report.

    Do not invent any values.
    """

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt}
    ]

    result = run_agent(messages)

    #LLM t3w9 kaynsa isjl -- gha n3yt l sql call nichan hna sa7a
    tool_results = result["tool_results"]
    prediction = tool_results.get("predict_fraud")
    explanation = tool_results.get("explain_fraud")
    report = result["report"]


    if not prediction or "error" in prediction:
        raise RuntimeError("Fraud prediction failed.")

    if not explanation or "error" in explanation:
        raise RuntimeError("SHAP explanation failed.")

    if not report:
        raise RuntimeError("AI investigation report was not generated.")

    #save zbl kaml
    save_result = save_fraud_report(
        transaction_id=transaction_id,
        prediction=prediction["prediction"],
        fraud_score=prediction["fraud_score"],
        raw_model_output=explanation["raw_model_output"],
        baseline=explanation["baseline"],
        explanation_method=explanation["explanation_method"],
        shap_explanation=explanation,
        ai_report=report
    )

    return {
        "report": report,
        "save_result": save_result
    }

















def main():

  messages = [
      {
          "role": "system",
          "content": SYSTEM_PROMPT
      }
  ]

  print("=" * 50)
  print("       FRAUD INVESTIGATION AGENT")
  print("=" * 50)
  print("Model:", MODEL_NAME)
  print("Type 'exit' to quit.")

  while True:

      user_input = read_multiline_input()

      if user_input.lower() in ("exit", "quit"):
          print("Agent stopped.")
          break

      if not user_input:
          continue

      messages.append({
          "role": "user",
          "content": user_input
      })

      try:
        run_agent(messages)

      except (URLError, HTTPError) as error:
          print("\nOllama communication error:", error)

      except Exception:
          print(f"\nTrace back errors:")
          traceback.print_exc()


if __name__ == "__main__":
    main()
