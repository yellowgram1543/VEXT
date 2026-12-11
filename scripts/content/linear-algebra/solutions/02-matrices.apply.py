# Reference solution for the A1.2 Apply stage. Used only by verify_chapter.py; never shipped to learners.

def matmul(A, B):
    m, n = len(A), len(A[0])
    if len(B) != n:
        raise ValueError(f'cannot multiply ({m}x{n}) by ({len(B)}x{len(B[0])})')
    k = len(B[0])
    C = [[0] * k for _ in range(m)]
    for i in range(m):
        for j in range(k):
            total = 0
            for l in range(n):
                total += A[i][l] * B[l][j]
            C[i][j] = total
    return C

def identity(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]

def matpow(A, k):
    result = identity(len(A))
    for _ in range(k):
        result = matmul(result, A)
    return result
