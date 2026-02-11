"""
CircuitExplainer: step-by-step analysis of a Qiskit QuantumCircuit.
Produces gate matrices, state vectors, Dirac notation, and phase hints for the frontend.
"""

import ast
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def check_phase(amplitude):
    """Explain phase in student-friendly terms."""
    if np.abs(amplitude) < 1e-10:
        return ""
    phase = np.angle(amplitude)
    if np.isclose(phase, np.pi) or np.isclose(phase, -np.pi):
        return "The state has a negative phase (180° flip)."
    elif np.isclose(phase, np.pi / 2):
        return "The state has an imaginary phase (+i)."
    elif np.isclose(phase, -np.pi / 2):
        return "The state has an imaginary phase (-i)."
    return ""


def parse_initial_state(spec, n_qubits):
    """
    Parse an initial state specification into a normalized state vector.

    Accepted formats (for the JSON payload):
    - None / empty string  -> default |00...0> state
    - String Dirac-style basis state, e.g. "|1000>", "1000"
      (interpreted like qiskit's from_label bitstring, length must be n_qubits)
    - Stringified Python/JSON list, e.g. "[1, 0, 0, 0]" or "[1, 0, 0, 0+0j]"
      -> treated as a full state vector in the computational basis
    - Direct list (already parsed from JSON) of real numbers or [re, im] pairs
      -> converted to a complex NumPy array.
    """
    dim = 2**n_qubits

    if spec is None:
        return None  # caller will use default |0...0>

    # If we received an empty string from the frontend, also use default.
    if isinstance(spec, str):
        text = spec.strip()
        if not text:
            return None

        # Dirac-like basis state, e.g. "|1000>" or "1000"
        if text.startswith("|") and text.endswith((">", "⟩")):
            text = text[1:-1].strip()
        # Now text should just be a bitstring if it's a basis state
        if set(text) <= {"0", "1"} and len(text) == n_qubits:
            index = int(text, 2)
            state = np.zeros(dim, dtype=complex)
            state[index] = 1.0
            return state

        # Otherwise, try to interpret it as a vector literal, e.g. "[1, 0, 0, 0]"
        try:
            value = ast.literal_eval(text)
        except Exception as e:  # pragma: no cover - defensive
            raise ValueError(f"Could not parse initial state string: {e}")
        spec = value

    # At this point, spec is not a string anymore. It should be a list-like.
    arr = np.asarray(spec, dtype=complex)

    # Support list of [re, im] pairs from JSON, e.g. [[1, 0], [0, 0], ...]
    if arr.ndim == 2 and arr.shape[1] == 2:
        arr = arr[:, 0] + 1j * arr[:, 1]

    arr = arr.flatten()
    if arr.size != dim:
        raise ValueError(f"Initial state has length {arr.size}, but expected {dim} elements for {n_qubits} qubits.")

    # Normalize if not already normalized
    norm = np.linalg.norm(arr)
    if norm == 0:
        raise ValueError("Initial state vector has zero norm.")
    if not np.isclose(norm, 1.0):
        arr = arr / norm

    return arr


class CircuitExplainer:
    """Builds step-by-step explanation: gate matrix, resulting state, Dirac form, and phase notes."""

    def __init__(self, qc: QuantumCircuit, initial_state=None):
        self.qc = qc
        self.n_qubits = qc.num_qubits
        self.dim = 2 ** self.n_qubits
        # If an initial state is provided, validate/normalize it once up front.
        if initial_state is not None:
            state = np.asarray(initial_state, dtype=complex).flatten()
            if state.size != self.dim:
                raise ValueError(
                    f"Initial state has length {state.size}, but expected {self.dim} elements for {self.n_qubits} qubits."
                )
            norm = np.linalg.norm(state)
            if norm == 0:
                raise ValueError("Initial state vector has zero norm.")
            if not np.isclose(norm, 1.0):
                state = state / norm
            self.initial_state = state
        else:
            self.initial_state = None

    def _state_to_dirac(self, state):
        """Turn state vector into LaTeX Dirac notation string."""
        kets = []
        for i, amp in enumerate(state):
            if np.abs(amp) < 1e-10:
                continue
            ket = f"|{format(i, f'0{self.n_qubits}b')}\\rangle"
            re, im = np.real(amp), np.imag(amp)
            if np.isclose(im, 0):
                coeff = np.round(re, 3)
                if np.isclose(np.abs(re), 1 / np.sqrt(2)):
                    coeff = r"\frac{1}{\sqrt{2}}" if re > 0 else r"-\frac{1}{\sqrt{2}}"
                kets.append(f"{coeff} {ket}" if coeff != 1 else ket)
            else:
                cstr = f"{np.round(re, 2)}+{np.round(im, 2)}i" if im >= 0 else f"{np.round(re, 2)}{np.round(im, 2)}i"
                kets.append(f"{cstr} {ket}")
        if not kets:
            return r"0"
        # Normalize display: if all coeffs are 1/sqrt(2), use fraction form
        if all(
            np.isclose(np.abs(amp), 1 / np.sqrt(2)) or np.isclose(np.abs(amp), 1)
            for amp in state
            if np.abs(amp) > 1e-10
        ):
            ket_part = " + ".join(
                f"|{format(i, f'0{self.n_qubits}b')}\\rangle"
                for i, amp in enumerate(state)
                if np.abs(amp) > 1e-10
            )
            return r"\frac{" + ket_part + r"}{\sqrt{2}}"
        return " + ".join(kets)

    def explain(self):
        """Run circuit step-by-step; return list of step dicts for JSON."""
        steps = []
        if self.initial_state is not None:
            current_state = self.initial_state.copy()
        else:
            # Default: |00...0> state
            current_state = np.zeros(self.dim, dtype=complex)
            current_state[0] = 1.0

        # Group instructions into "blocks" separated by barriers.
        # Each block becomes one combined unitary U (a single step in the explanation),
        # so that parallel H layers or multiple gates before a barrier are shown together.
        blocks = []
        current_block = []
        for instruction in self.qc.data:
            gate = instruction.operation
            # In Qiskit, barriers appear as operations named "barrier".
            if getattr(gate, "name", "").lower() == "barrier":
                if current_block:
                    blocks.append(current_block)
                    current_block = []
                continue
            current_block.append(instruction)
        if current_block:
            blocks.append(current_block)

        step_num = 1
        for block in blocks:
            # Build a temporary circuit for this block and get its full-system matrix.
            temp_qc = QuantumCircuit(self.n_qubits)
            for instruction in block:
                temp_qc.append(instruction.operation, instruction.qubits)
            step_matrix = Operator(temp_qc).data

            # Evolve state through the entire block (all gates between barriers).
            current_state = step_matrix @ current_state

            # Collect gate names and qubits involved in this block for explanation.
            gate_names = [inst.operation.name.upper() for inst in block]
            all_qubit_indices = []
            for inst in block:
                for q in inst.qubits:
                    idx = self.qc.find_bit(q).index
                    if idx not in all_qubit_indices:
                        all_qubit_indices.append(idx)
            all_qubit_indices = sorted(all_qubit_indices)

            # Gate matrix as list of lists (real and imag parts for heatmap).
            matrix_real = np.real(step_matrix).tolist()
            matrix_imag = np.imag(step_matrix).tolist()

            # Dirac string for this state
            dirac = self._state_to_dirac(current_state)

            # Short explanation text
            if len(block) == 1:
                gate_label = gate_names[0]
                q_str = ",".join(map(str, all_qubit_indices))
                explanation = f"Apply {gate_label} on qubit(s) {q_str}. Multiply the state by the gate matrix below."
                display_gate = gate_label
            else:
                q_str = ",".join(map(str, all_qubit_indices))
                # If this is a pure H layer (only H gates), say that explicitly.
                if all(name == "H" for name in gate_names):
                    explanation = (
                        f"Apply an H layer on qubits {q_str} (all H gates in this layer act in parallel). "
                        "The combined unitary U below is the product of these gates."
                    )
                    display_gate = "H-LAYER"
                else:
                    joined = " then ".join(gate_names)
                    explanation = (
                        f"Apply the following gates in this block (between barriers) on qubits {q_str}: {joined}. "
                        "The combined unitary U below is their product."
                    )
                    display_gate = "BLOCK"

            # Phase hint from first non-zero amplitude (for teaching)
            phase_note = ""
            for amp in current_state:
                if np.abs(amp) > 1e-10:
                    phase_note = check_phase(amp)
                    break

            step_data = {
                "step": step_num,
                "gate": display_gate,
                "qubits": all_qubit_indices,
                "explanation": explanation,
                "dirac": dirac,
                "state_vector": [[float(np.real(x)), float(np.imag(x))] for x in current_state],
                "matrix_real": matrix_real,
                "matrix_imag": matrix_imag,
                "phase_note": phase_note,
            }
            steps.append(step_data)
            step_num += 1

        return {"steps": steps, "num_qubits": self.n_qubits}
