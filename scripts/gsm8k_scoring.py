"""Exact numeric scoring of the final balanced boxed expression; never evaluate code."""
import ast
from fractions import Fraction
import re

METHOD = "numeric_equivalence_v2"
POLICY = {
    "method": METHOD, "answer_region": "last balanced boxed expression only",
    "equivalence": "exact rational arithmetic; all equality/approximation components must agree",
    "malformed_or_ambiguous": "incorrect", "legacy_score": "preserved separately",
}
UNIT_WORDS = set("""
 dollar dollars usd cent cents euro euros pound pounds lb lbs kg kilogram kilograms
 gram grams g ton tons ounce ounces oz meter meters metre metres m cm centimeter
 centimeters mm millimeter millimeters millimetre millimetres kilometre kilometres kilometer kilometers km foot feet ft inch inches
 yard yards mile miles hour hours hr hrs minute minutes min mins second seconds sec
 day days week weeks month months year years percent percentage per square squared
 cubic cubed degree degrees liter liters litre litres gallon gallons ml milliliter
 milliliters item items unit units total altogether each person persons people student
 students child children kid kids book books page pages copy copies ticket tickets
 recipe recipes marble marbles apple apples egg eggs car cars bus buses train trains
 animal animals duck ducks cow cows sheep dog dogs cat cats kitten kittens tail tails
 tree trees flower flowers plant plants seed seeds bag bags box boxes bottle bottles
 can cans jar jars pan pans cupcake cupcakes cookie cookies cake cakes piece pieces
 stick sticks coin coins toy toys game games video videos class classes vacation
 vacations shirt shirts hat hats pair pairs sock socks shoe shoes rope ropes ball
 balls step steps point points seat seats table tables chair chairs room rooms house
 houses floor floors stall stalls student students sandwich sandwiches loaf loaves
 roll rolls pizza pizzas pencil pencils pen pens candy candies lollipop lollipops
 job jobs worker workers employee employees customer customers friend friends
 download downloads song songs record records bolt bolts glass glasses cup cups dozen
 dozens packet packets pack packs yogurt yogurts lesson lessons session sessions
 worm worms insect insects fish hamburger hamburgers lap laps race races sprint sprints
""".split())


def _group(text, start):
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        raise ValueError("expected_braced_argument")
    depth = 1
    for index in range(start + 1, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index], index + 1
    raise ValueError("unbalanced_box_or_fraction")


def final_box(text):
    pattern = re.compile(r"\\boxed\s*\{")
    cursor, content = 0, None
    while match := pattern.search(text, cursor):
        content, cursor = _group(text, match.end() - 1)
    if content is None:
        raise ValueError("missing_box")
    if not content.strip() or len(content) > 512:
        raise ValueError("empty_or_oversized_box")
    return content


def _strip_unit(match):
    label = match.group(1).strip().lower()
    words = re.findall(r"[a-z]+", label)
    if not words or any(word not in UNIT_WORDS for word in words) or re.search(r"[^a-z\s/.-]", label):
        raise ValueError("unsupported_text_in_answer")
    return ""


def _fractions(text):
    pattern = re.compile(r"\\(?:dfrac|tfrac|frac)(?![a-zA-Z])")
    while match := pattern.search(text):
        numerator, position = _group(text, match.end())
        denominator, end = _group(text, position)
        replacement = f"(({_fractions(numerator)})/({_fractions(denominator)}))"
        text = text[:match.start()] + replacement + text[end:]
    return text


def parse_component(text):
    text = text.replace("−", "-").replace("×", "*").replace("÷", "/").replace("{,}", ",")
    text = re.sub(r"\\(?:text|mathrm|textrm)\s*\{([^{}]*)\}(?:\s*\^\s*\{?[23]\}?)?", _strip_unit, text)
    text = re.sub(r"\\(?:displaystyle|left|right|quad|qquad)(?![a-zA-Z])", "", text)
    text = re.sub(r"\\(?:times|cdot)(?![a-zA-Z])", "*", text)
    text = re.sub(r"\\(?:,|;|!| )", "", text)
    text = re.sub(r"\\?[$£€]", "", text).replace(r"\%", "%")
    text = re.sub(r"%\s*$", "", text)
    text = re.sub(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d,])", lambda m: m.group().replace(",", ""), text)
    # Support plain trailing unit labels, without accepting free-form prose.
    trailing = re.search(r"\s+([a-zA-Z][a-zA-Z\s/.-]*)$", text)
    if trailing:
        _strip_unit(trailing)
        text = text[:trailing.start()]
    text = _fractions(text).replace("{", "(").replace("}", ")").replace("^", "**").strip()
    text = re.sub(r"(?<=[0-9)])\s*(?=\()", "*", text)
    text = re.sub(r"(?<=\))\s*(?=\d)", "*", text)
    if not text or re.search(r"[^0-9eE.+*/()\s-]", text) or re.search(r"\d{41}", text):
        raise ValueError("unsupported_numeric_expression")
    if any(abs(int(value)) > 100 for value in re.findall(r"[eE]([+-]?\d+)", text)):
        raise ValueError("scientific_exponent_too_large")
    tree = ast.parse(text, mode="eval")
    if len(list(ast.walk(tree))) > 80:
        raise ValueError("expression_too_complex")

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(ast.get_source_segment(text, node))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, ast.Div):
                value = left / right
            elif isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right) <= 12:
                value = left ** int(right)
            else:
                raise ValueError("unsupported_operator")
        else:
            raise ValueError("unsupported_expression_node")
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 4096:
            raise ValueError("number_too_large")
        return value

    return evaluate(tree.body)


def parse_final_numeric(generation):
    """Parsing is independent of the reference answer, including equality chains."""
    try:
        content = final_box(generation)
        components = re.split(r"\\(?:approx|simeq)(?![a-zA-Z])|[=≈]", content)
        values = [parse_component(component) for component in components]
        if any(value != values[0] for value in values[1:]):
            raise ValueError("contradictory_numeric_values")
        return {"value": str(values[0]), "status": "parsed", "boxed_content": content}
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError) as error:
        return {"value": None, "status": "rejected", "reason": str(error)}


class NumericEquivalenceEvaluator:
    """Keep the original evaluator's verdict alongside the opt-in numeric score."""
    def __init__(self, legacy_evaluator):
        self.legacy = legacy_evaluator

    async def eval_single(self, row):
        legacy = await self.legacy.eval_single(dict(row))
        parsed = parse_final_numeric(row["generation"])
        expected = Fraction(str(row["expected_answer"]).replace(",", ""))
        correct = parsed["value"] is not None and Fraction(parsed["value"]) == expected
        return {**legacy, "legacy_symbolic_correct": bool(legacy["symbolic_correct"]),
                "legacy_predicted_answer": legacy.get("predicted_answer"),
                "legacy_answer_extraction_failed": legacy.get("predicted_answer") is None,
                "numeric_symbolic_correct": bool(correct), "symbolic_correct": bool(correct),
                "predicted_answer": parsed["value"], "numeric_parse": parsed, "scoring_method": METHOD}
