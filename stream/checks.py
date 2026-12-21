"""Exercise the scorer on synthetic guesses and development annotations, never on a test file."""

from judge import *
from paired import snippets
from field import K


def checks():
    z = np.array(
        [[90, 500, -1200, 400], [100, 500, -1200, 400], [110, 800, -1000, 400]]
    )
    times = z[:, 0] * SECONDS
    targets = np.array(
        [[times[0], times[2], 500, -1200, 400], [times[1], times[2], 800, -1000, 400]]
    )
    poses = np.stack([targets[:, 2:], targets[:, 2:]])
    q = count(z, 0.0, targets, poses)[0]
    assert q == [2] * 8
    assert count(z[:2], 0.0, targets, poses)[0][0] == 1
    assert count(z, 2.0, targets, poses)[0][0] == 0
    cases = read(ANCHOR)["cases"]["tune"]
    n = len(cases)
    signals = np.zeros((n, K, 4), int)
    signals[:, :, 0] = np.arange(K) * 22 + 12
    signals[:, :, 1:] = [500, -1200, 400]
    mock = {k: signals for k in (MAIN, *BASE, *BLENDS, "reverse")}
    mock.update(
        ids=[c[0] for c in cases], origin=[2.0] * n, lengths=[int(5.0 * HZ)] * n
    )
    result = assess("tune", mock)
    assert result["primary"]["lead"] == 0 and result["primary"]["ci"] == [0, 0]
    assert len(result["targets"]) == 383
    print("Checks passed. Identical fixtures agree across all 383 development events.")


if __name__ == "__main__":
    checks()
