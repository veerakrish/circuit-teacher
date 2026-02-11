"""
Flask backend: execute user Qiskit code and return step-by-step explanation.
"""

from flask import Flask, request, jsonify, send_from_directory
import os

app = Flask(__name__, static_folder="static", static_url_path="")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/explain", methods=["POST"])
def explain_circuit():
    data = request.get_json() or {}
    user_code = data.get("code")
    initial_state_spec = data.get("initial_state")

    if not user_code or not user_code.strip():
        return jsonify({"error": "No code provided."}), 400

    local_env = {}
    try:
        exec(user_code.strip(), {"__builtins__": __builtins__}, local_env)
        qc = local_env.get("qc")
        if qc is None:
            return jsonify({"error": "Please name your circuit object 'qc'."}), 400
        if not hasattr(qc, "num_qubits") or not hasattr(qc, "data"):
            return jsonify({"error": "'qc' must be a Qiskit QuantumCircuit."}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    try:
        from circuit_explainer import CircuitExplainer, parse_initial_state

        # Parse optional initial state specification (Dirac or vector).
        if initial_state_spec is not None:
            try:
                initial_state = parse_initial_state(initial_state_spec, qc.num_qubits)
            except ValueError as ve:
                return jsonify({"error": f"Invalid initial state: {ve}"}), 400
        else:
            initial_state = None

        explainer = CircuitExplainer(qc, initial_state=initial_state)
        result = explainer.explain()
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Explainer error: {str(e)}"}), 500


if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(debug=True, port=5000)
