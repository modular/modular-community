# Smoke test for the packaged molina (run by conda.recipe/recipe.yaml):
# imports the installed molina.mojoc, solves a small system with cg and with
# SparseLDLT, and runs a loop on the thread pool.

from std.testing import assert_almost_equal, assert_equal

from molina import CSRMatrix, SparseLDLT, cg, jacobi, real_vector_from_list
from molina.parallel import num_chunks, parallel_ranges


def main() raises:
    # [[4, 1], [1, 3]] x = [1, 2]: x = [1/11, 7/11]
    var A = CSRMatrix.from_coo(
        2, 2, [0, 0, 1, 1], [0, 1, 0, 1], [4.0, 1.0, 1.0, 3.0]
    )
    var b = real_vector_from_list([1.0, 2.0])
    var x = cg(A, b, M=jacobi(A), rtol=1e-14).take_x()
    assert_almost_equal(x.unsafe_get(0), 1.0 / 11.0, atol=1e-14, rtol=0)
    assert_almost_equal(x.unsafe_get(1), 7.0 / 11.0, atol=1e-14, rtol=0)
    var y = SparseLDLT(A).solve(b)
    assert_almost_equal(y.unsafe_get(0), 1.0 / 11.0, atol=1e-15, rtol=0)
    assert_almost_equal(y.unsafe_get(1), 7.0 / 11.0, atol=1e-15, rtol=0)

    # every index visited once, on the pool's threads
    var n = 100_003
    var hits = List[Int](length=n, fill=0)
    var hp = hits.unsafe_ptr()

    def body(chunk: Int, lo: Int, hi: Int) {hp}:
        for i in range(lo, hi):
            hp[unsafe_offset=i] += 1

    parallel_ranges(n, 0, body)
    for h in hits:
        assert_equal(h, 1)
    print("molina package OK (", num_chunks(n, 0), "chunks )")
