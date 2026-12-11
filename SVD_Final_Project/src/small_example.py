
import numpy as np
from fractions import Fraction

from methods import (
    my_gauss_solve,
    my_als,
    my_rmse,
    report
)

# Step 1: Create the small rating matrix

R = np.array([
    [5., 4., 0.],
    [4., 0., 2.],
    [0., 3., 1.]
])

# 1 means the rating is known
# 0 means the rating is missing
M = np.array([
    [1, 1, 0],
    [1, 0, 1],
    [0, 1, 1]
], dtype=bool)

lam = 1.0
k = 1

print("\nSTEP 1: Rating matrix")
print("R =")
print(R)

print("\nMask =")
print(M.astype(int))


# Step 2: Initialize the movie vectors

V = np.array([
    [1.],
    [2.],
    [1.]
])

print("\nSTEP 2: Initial movie vectors")
print("V =")
print(V)


# Step 3: Update the user vectors

U = np.zeros((3, k))

print("\nSTEP 3: User updates")

for u in range(3):

    rated = M[u]
    Vu = V[rated]
    ru = R[u, rated]

    A = Vu.T @ Vu + lam * np.eye(k)
    b = Vu.T @ ru

    U[u] = my_gauss_solve(A, b)

    print(f"\nUser {u + 1}")
    print("A =", A)
    print("b =", b)
    print("u =", U[u])

print("\nUpdated user matrix U =")
print(U)


# Step 4: Update the movie vectors

V_new = np.zeros((3, k))

print("\nSTEP 4: Movie updates")

for i in range(3):

    rated = M[:, i]
    Ui = U[rated]
    ri = R[rated, i]

    A = Ui.T @ Ui + lam * np.eye(k)
    b = Ui.T @ ri

    V_new[i] = my_gauss_solve(A, b)

    print(f"\nMovie {i + 1}")
    print("A =", A)
    print("b =", b)
    print("v =", V_new[i])

V = V_new

print("\nUpdated movie matrix V =")
print(V)


# Step 5: Calculate the objective function

def objective(U, V):
    predicted = U @ V.T
    error = np.sum(((R - predicted) * M) ** 2)
    regularization = lam * (
        np.sum(U ** 2) + np.sum(V ** 2)
    )
    return error + regularization


U_initial = np.zeros((3, k))
V_initial = np.array([[1.], [2.], [1.]])

J_initial = objective(U_initial, V_initial)
J_final = objective(U, V)

print("\nSTEP 5: Objective function")
print("Initial J =", J_initial)
print("Final J =", J_final)


# Step 6: Check our Gaussian elimination solver

print("\nSTEP 6: Gaussian elimination verification")

rated = M[0]
Vu = V_initial[rated]
ru = R[0, rated]

A = Vu.T @ Vu + lam * np.eye(k)
b = Vu.T @ ru

mine = my_gauss_solve(A, b)
reference = np.linalg.solve(A, b)

report("Gaussian vs NumPy solve", mine, reference)


# Step 7: Exact fraction for the first user

print("\nSTEP 7: Exact fraction")

numerator = int((Vu.T @ ru).item())
denominator = int((Vu.T @ Vu).item() + lam)

exact_fraction = Fraction(numerator, denominator)

print("Numerator =", numerator)
print("Denominator =", denominator)
print("First user exact fraction =", exact_fraction)
print("Decimal =", float(exact_fraction))


# Step 8: Predict the missing ratings

print("\nSTEP 8: Predicted rating matrix")

R_pred = U @ V.T

print("Predicted matrix =")
print(np.round(R_pred, 4))

print("\nPredictions for missing ratings:")

for u in range(3):
    for i in range(3):
        if not M[u, i]:
            print(
                f"User {u + 1}, Movie {i + 1}: "
                f"{R_pred[u, i]:.4f}"
            )


# Step 9: Verify that the objective decreased

print("\nSTEP 9: Final verification")

print("Initial objective:", round(J_initial, 6))
print("Final objective:", round(J_final, 6))
print("Objective decreased:", J_final <= J_initial)

print("\nSmall example completed successfully!")
