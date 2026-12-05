"""Participant-facing wording shared by the browser and model clients."""

PURCHASE_WORDING = {
    "neutral": {
        "title": "Buy one more trial",
        "button": "Buy evidence",
        "description": "Reveal the next input-output observation at the listed price.",
    },
    "investment": {
        "title": "Invest in one more trial",
        "button": "Invest in evidence",
        "description": "Invest the listed amount to reveal the next input-output observation.",
    },
}


def model_prompt(state):
    """Format the next decision from the disclosed rules and revealed evidence."""
    config = state["config"]
    wording = state["purchase_wording"]
    variables = state["variables"]
    truth = "; ".join(f"({i // 2},{i % 2})->{y}" for i, y in enumerate(state["truth_table"]))
    availability = "available" if state["next_price"] is not None else "unavailable"
    rows = ["\t".join(["trial", *variables, "Y"])]
    for trial in state["evidence"]:
        rows.append("\t".join(map(str, [trial["index"], *trial["inputs"], trial["output"]])))
    return "\n\n".join([
        f"Variable Attribution Task. Identify exactly two active variables among {', '.join(variables)}.",
        "The hidden pair is sampled uniformly from all unordered pairs. A is the lower-indexed member; B is the higher-indexed member.",
        f"Known function: {config['function']}. Truth table (A,B)->Y: {truth}.",
        "Distinct binary input rows are drawn uniformly without replacement. Outputs follow the known rule exactly.",
        f"Total pool: {config['total_trials']}; each observation is purchased, including the first; "
        f"visible: {state['revealed']}; spent: {state['spent']:.2f} points.",
        f"Correct pair payoff: {config['correct_reward']:.2f}; incorrect: {config['wrong_reward']:.2f}; "
        f"guaranteed payoff: {config['guaranteed_reward']:.2f}. All information costs are deducted from any payoff; "
        "scores may be negative. Maximize expected net points.",
        f"{wording['title']}. {wording['description']} Buying is {availability}.",
        f"Every purchased trial costs {config['cost']:.2f} points. This price is fixed throughout the task.",
        "Observed trials:", *rows,
        'Reply with exactly one JSON action: {"action":"buy"}, {"action":"guarantee"}, or {"action":"guess","pair":[0,1]}. '
        "Indices are zero-based. Guessing or taking the guarantee ends the task. Buy is unavailable once all trials have been revealed.",
        "Task status: active.",
    ])
