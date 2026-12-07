import math

def split_detected_string(detected_string):
    equation = []
    detected_arr = detected_string.split()
    number = 0
    making_num = False
    for x in range(len(detected_arr)):
        if detected_arr[x].isdecimal():
            making_num = True
            if making_num:
                number = number *10 + int(detected_arr[x])
            else:
                number = int(detected_arr[x])
        else:
            if making_num:
                equation.append({"rodzaj": "liczba", "wartości":number})
                number = 0
                making_num = False
            if detected_arr[x] in ["plus", "minus", "mnozenie_gwiazdka", "mnozenie_kropka", "mnozenie_x",
                                   "dzielenie_dwukropek", "dzielenie_slash", "dzielenie_ulamek", "modulo",
                                   "calka", "pochodna", "symbol_sumy", "znak_iloczynu", "pierwiastek", "silnia"]:
                equation.append({"rodzaj": "znak", "wartości":detected_arr[x]})
            elif detected_arr[x] in ["otwarcie1", "zamkniecie1", "otwarcie2", "zamkniecie2", "otwarcie3", "zamkniecie3"]:
                equation.append({"rodzaj":"nawias", "wartości":detected_arr[x]})
            elif detected_arr[x] == "rowna_sie":
                equation.append({"rodzaj": "=", "wartości":detected_arr[x]})
            elif detected_arr[x] in ["e", "pi", "x", "y", "z"]:
                equation.append({"rodzaj": "char", "wartości":detected_arr[x]})

    if making_num:
        equation.append({"rodzaj": "liczba", "wartości": number})
    return equation

def middle_symbol(num1, num2, character):
    match character:
        case "plus":
            return num1 + num2
        case "minus":
            return num1 - num2
        case "mnozenie_gwiazdka" | "mnozenie_x" | "mnozenie_kropka":
            return num1 * num2
        case "dzielenie_dwukropek" | "dzielenie_slash" | "dzielenie_ulamek":
            if(num2==0):
                print("Nie mozna dzielić przez 0")
            else:
                return num1 / num2
        case "modulo":
            return num1 % num2

def symbol_first(num, character):
    match character:
        case "pierwiastek":
            return math.sqrt(num)
        case "silnia":
            return math.factorial(num)
        case "całka":
            return "ten znak nie jest obsługiwany"
        case "pochodna":
            return "ten znak nie jest obsługiwany"
        case "symbol_sumy":
            return "ten znak nie jest obsługiwany"
        case "znak_iloczynu":
            return "ten znak nie jest obsługiwany"

def change_to_negative_number(equation):
    res = []
    for i, token in enumerate(equation):
        if token.get("rodzaj") == "znak" and token.get("wartości") == "minus":
            if i == 0:
                part_of_bigger_equasion = False
            else:
                previous = equation[i - 1]
                previous_type = previous.get("rodzaj")
                previous_val = str(previous.get("wartości", ""))
                part_of_bigger_equasion = (
                    previous_type == "liczba"
                    or (
                        previous_type == "nawias"
                        and "zamkniecie" in previous_val
                    )
                )

            if not part_of_bigger_equasion:
                res.append({"rodzaj": "liczba", "wartości": 0})

        res.append(token)
    return res

def do_math_operations(eq, unknown_val=None):
    equation = [dict(t) for t in eq]
    for i in range(len(equation)):
        if equation[i].get("rodzaj") == "char":
            val = equation[i].get("wartości")
            if val in ["x", "y", "z"] and unknown_val is not None:
                equation[i] = {"rodzaj": "liczba", "wartości": unknown_val}
            elif val == "e":
                equation[i] = {"rodzaj": "liczba", "wartości": math.e}
            elif val == "pi":
                equation[i] = {"rodzaj": "liczba", "wartości": math.pi}

    equation = change_to_negative_number(equation)
    while True:
        bracket_open = -1
        for i in range(len(equation)):
            if equation[i].get("rodzaj") == "nawias" and "otwarcie" in str(equation[i].get("wartości", "")):
                bracket_open = i
        if bracket_open == -1:
            break

        bracket_close = -1
        for i in range(bracket_open+1, len(equation)):
            if equation[i].get("rodzaj") == "nawias" and "zamkniecie" in str(equation[i].get("wartości", "")):
                bracket_close = i
                break
        if bracket_close == -1:
            return "Niedomknięty nawias"

        bracket_content = equation[bracket_open+1: bracket_close]
        bracket_content_res = do_math_operations(bracket_content, unknown_val)

        if isinstance(bracket_content_res, str):
            return bracket_content_res

        equation[bracket_open:bracket_close + 1] = [{"rodzaj": "liczba", "wartości": bracket_content_res}]

    x = 0
    while x < len(equation):
        if equation[x].get("rodzaj") == "znak" and equation[x].get("wartości") == "silnia":
            res = symbol_first(equation[x - 1]["wartości"], equation[x]["wartości"])
            equation[x - 1:x + 1] = [{"rodzaj": "liczba", "wartości": res}]
            x = 0
        else:
            x = x + 1
    x = 0
    while x < len(equation):
        if equation[x].get("rodzaj") == "znak" and equation[x].get("wartości") in [
            "mnozenie_gwiazdka", "mnozenie_kropka", "mnozenie_x",
            "dzielenie_dwukropek", "dzielenie_slash", "dzielenie_ulamek", "modulo"]:
            res = middle_symbol(equation[x-1]["wartości"], equation[x+1]["wartości"], equation[x]["wartości"])
            equation[x - 1:x + 2] = [{"rodzaj": "liczba", "wartości": res}]
            x = 0
        else: x = x + 1
    x = 0
    while x < len(equation):
        if equation[x].get("rodzaj") == "znak" and equation[x].get("wartości") in ["plus", "minus"]:
            res = middle_symbol(equation[x-1]["wartości"], equation[x+1]["wartości"], equation[x]["wartości"])
            equation[x - 1:x + 2] = [{"rodzaj": "liczba", "wartości": res}]
            x = 0
        else: x = x + 1
    if len(equation) == 1 and equation[0].get("rodzaj") == "liczba":
        return equation[0]["wartości"]
    return f"Błąd w strukturze wyrażenia: {equation}"

# dopisać pierwiastek

def resolve_equation(equation):
    # ten kod nie policzy x*x
    idx_eq = -1
    for i, token in enumerate(equation):
        if token["rodzaj"] == "=":
            idx_eq = i
            break
    if idx_eq == -1:
        return do_math_operations(equation)

    left_side = equation[:idx_eq]
    right_side= equation[idx_eq+1:]

    l0 = do_math_operations(left_side, 0) #lewa strona równania f(0)
    l1 = do_math_operations(left_side, 1) #lewa strona równania f(1)
    if not isinstance(l0, (int, float)) or not isinstance(l1, (int, float)):
        return f"Błąd liczenia lewej strony: l0={l0}, l1={l1}"
    a_left = l1-l0
    b_left = l0

    p0 = do_math_operations(right_side, 0)
    p1 = do_math_operations(right_side, 1)
    if not isinstance(p0, (int, float)) or not isinstance(p1, (int, float)):
        return f"Błąd liczenia lewej strony: p0={p0}, p1={p1}"
    a_right = p1 - p0
    b_right = p0
    a = a_left - a_right
    b = b_right - b_left

    if a == 0:
        if b == 0:
            return "Równanie tożsamościowe (nieskończenie wiele rozwiązań)"
        return "Równanie sprzeczne (brak rozwiązań)"

    return b / a

print("3 + 4 * 8 ->", resolve_equation(split_detected_string("3 plus 4 mnozenie_gwiazdka 8")))
print("5x - 2 = 3x + 4 ->", resolve_equation(split_detected_string("5 mnozenie_gwiazdka x minus 2 rowna_sie 3 mnozenie_gwiazdka x plus 4")))
print("4x + 1 = 11 ->", resolve_equation(split_detected_string("4 mnozenie_gwiazdka x plus 1 rowna_sie 11")))