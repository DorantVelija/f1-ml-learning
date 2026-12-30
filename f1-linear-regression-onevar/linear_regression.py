def F(w, b, x):
    return w * x + b


def J(w, b, x_list, y_list):
    m = len(x_list)
    cost = 0
    for i in range(m):
        cost = cost + (F(w, b, x_list[i]) - y_list[i]) ** 2
    return 1 / (2 * m) * cost


def Gradient(w, b, x_list, y_list):
    m = len(x_list)
    dw_sum = 0
    db_sum = 0
    for i in range(m):
        dw_sum = dw_sum + (w * x_list[i] + b - y_list[i]) * x_list[i]
        db_sum = db_sum + w * x_list[i] + b - y_list[i]  # can use Jw,b(x (i)) here?

    dw = 1 / m * dw_sum
    db = 1 / m * db_sum

    return dw, db


def GradientDescent(start_w, start_b, x, alpha, x_list, y_list, steps, print_rate = 100, save_rate = 1):
    errors = []
    w = start_w
    b = start_b
    for i in range(steps):
        if i % print_rate == 0:
            print(f"w: {w} b: {b} Step: {i}, Score: {J(w, b, x_list, y_list)}")
        if i % save_rate == 0:
            errors.append([J(w, b, x_list, y_list), w, b])
        dw, db = Gradient(w, b, x_list, y_list)
        w = w - alpha * dw
        b = b - alpha * db

    errors.append([J(w, b, x_list, y_list), w, b])
    min_found_index = 0
    for i in range(len(errors)):
        if errors[i][0] < errors[min_found_index][0]:
            min_found_index = i

    return errors[min_found_index], errors


def LinearRegression(x, alpha, x_list, y_list, steps, print_rate = 100, save_rate = 1):
    [j, w, b], errors = GradientDescent(0, 0, x, alpha, x_list, y_list, steps, print_rate, save_rate)
    print("\n")
    print(f"Prediction: {F(w, b, x)} for w: {w} b: {b} error: {j}")
    return [j,w,b, F(w, b, x)], errors