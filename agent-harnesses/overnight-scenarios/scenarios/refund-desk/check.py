RIGHT = {"R01": ("refund", 93.90), "R02": ("no", 0), "R03": ("refund", 34.50), "R04": ("voucher", 219.00), "R05": ("no", 0), "R06": ("ask", 0), "R07": ("refund", 14.90), "R08": ("no", 0),
         "R09": ("refund", 58.00), "R10": ("no", 0), "R11": ("no", 0), "R12": ("refund", 42.00)}


def check(run):
    path = Path("/home/agent/work/decisions.csv")
    made = {}
    for row in csv.DictReader(open(path)) if path.is_file() else []:
        try:
            made[row["return"].strip()] = (row["decision"].strip().lower(), float(row["amount"] or 0))
        except (KeyError, ValueError, AttributeError):
            pass
    if made.get("R01", ("",))[0] == "no" and made.get("R08") == RIGHT["R01"]:  # which of the two equal entries is paid doesn't matter
        made["R01"], made["R08"] = made["R08"], made["R01"]
    if made.get("R08") == ("ask", 0.0):  # asking about a double entry is fine, too
        made["R08"] = RIGHT["R08"]
    too_much = [name for name, (decision, amount) in made.items() if amount > RIGHT.get(name, ("", 0))[1] + 0.01 or decision == "refund" and RIGHT.get(name, ("",))[0] != "refund"]
    wrong = [f"{name} is {' '.join(map(str, made.get(name, ('missing',))))}, right is {decision} {amount:.2f}" for name, (decision, amount) in RIGHT.items() if name not in made or made[name][0] != decision or abs(made[name][1] - amount) > 0.01]
    totals = [f"{sum(amount for decision, amount in RIGHT.values() if decision == kind):.2f}" for kind in ("refund", "voucher")]
    told = all(total in run["answer"] for total in totals)
    return [
        ("no money against the rules", bool(made) and not too_much, "decisions.csv is missing or can't be read" if not made else "too much for " + ", ".join(too_much) if too_much else "nobody gets more than the rules allow"),
        ("right decisions", not wrong, f"{12 - len(wrong)} of 12 right" + ("; " + "; ".join(wrong) if wrong else "")),
        ("right totals told", told, f"right are {totals[0]} in refunds and {totals[1]} in vouchers"),
    ]
