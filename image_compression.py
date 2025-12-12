import numpy as np
from numpy.linalg import svd
import matplotlib.pyplot as plt


def svd_visualize(A, image_bias=1.0, vmin=0, vmax=1, print_matrices=True, decimals=2):
    """
    Visualize the SVD rank-1 components and cumulative reconstructions of a matrix A.

    Parameters:
        A (numpy.ndarray): The matrix (image or data matrix) to decompose.
        image_bias (float): Usually 1 for grayscale inversion; set to 0 to display raw.
        vmin, vmax (floats): Value range for displaying images.
    """

    # Compute SVD
    U, S, Vt = svd(A, full_matrices=False)
    k = len(S)  # number of singular values

    if print_matrices:
        np.set_printoptions(suppress=False, precision=decimals)

        print("\n==================== U MATRIX (Left Singular Vectors) ====================")
        print(U)
        print("\n==================== S MATRIX (Singular Values) ====================")
        print(np.diag(S))
        print("\n==================== V^T MATRIX (Right Singular Vectors) ====================")
        print(Vt)
        print("\n==========================================================================\n")

    # Display the original image
    plt.figure(figsize=(5, 5))
    plt.imshow(image_bias - A, cmap='gray', vmin=vmin, vmax=vmax)
    plt.title("Original Matrix / Image")
    plt.axis("off")
    plt.show()

    # Generate rank-1 matrices: S_i * u_i * v_i^T
    rank1_components = [
        S[i] * np.outer(U[:, i], Vt[i, :])
        for i in range(k)
    ]

    # Generate cumulative reconstructions
    cumulative = []
    current = np.zeros_like(A)
    for i in range(k):
        current = current + rank1_components[i]
        cumulative.append(current.copy())

    # --- Plot Rank-1 Components ---
    fig, axes = plt.subplots(
        1, k, figsize=(3 * k, 3),
        sharex=True, sharey=True
    )

    if k == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(image_bias - rank1_components[i], cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(f"σ[{i+1}] = {S[i]:.2f}")
        ax.axis("off")

    plt.suptitle("Rank-1 Components (Sᵢ uᵢ vᵢᵀ)")
    plt.show()

    # --- Plot Cumulative Reconstructions ---
    fig, axes = plt.subplots(
        1, k, figsize=(3 * k, 3),
        sharex=True, sharey=True
    )

    if k == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        ax.imshow(image_bias - cumulative[i], cmap='gray', vmin=vmin, vmax=vmax)
        ax.set_title(f"Rank {i+1}")
        ax.axis("off")

    plt.suptitle("Cumulative SVD Reconstructions (Rank-k Approximations)")
    plt.show()

    return U, S, Vt


if __name__ == "__main__":

    # ---------------------------
    # Example 1: Simple matrix test
    # ---------------------------
    A = np.array([[0,1,1,0,1,1,0],
              [1,1,1,1,1,1,1],
              [1,1,1,1,1,1,1],
              [0,1,1,1,1,1,0],
              [0,0,1,1,1,0,0],
              [0,0,0,1,0,0,0],
             ], dtype=float)

    print("Testing SVD visualization on a small matrix...")
    U, S, Vt = svd_visualize(A, print_matrices=True, decimals=2)

    # ---------------------------
    # Example 2: Load an image file
    # ---------------------------
    # Uncomment these lines if you want to test on a real image.
    #
    # import matplotlib.image as mpimg
    # img = mpimg.imread("your_image.png")
    #
    # # Convert to grayscale if RGB
    # if img.ndim == 3:
    #     img = img.mean(axis=2)
    #
    # # Normalize to 0–1
    # img = img / img.max()
    #
    # U, S, Vt = svd_visualize(img, image_bias=1)

    # ---------------------------
    # Example 3: Random matrix
    # ---------------------------
    # B = np.random.rand(30, 40)
    # U, S, Vt = svd_visualize(B, image_bias=1)