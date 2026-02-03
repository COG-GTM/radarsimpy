"""
System level test for CFAR

---

- Copyright (C) 2018 - PRESENT  radarsimx.com
- E-mail: info@radarsimx.com
- Website: https://radarsimx.com

::

    ██████╗  █████╗ ██████╗  █████╗ ██████╗ ███████╗██╗███╗   ███╗██╗  ██╗
    ██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔════╝██║████╗ ████║╚██╗██╔╝
    ██████╔╝███████║██║  ██║███████║██████╔╝███████╗██║██╔████╔██║ ╚███╔╝ 
    ██╔══██╗██╔══██║██║  ██║██╔══██║██╔══██╗╚════██║██║██║╚██╔╝██║ ██╔██╗ 
    ██║  ██║██║  ██║██████╔╝██║  ██║██║  ██║███████║██║██║ ╚═╝ ██║██╔╝ ██╗
    ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝╚═╝     ╚═╝╚═╝  ╚═╝

"""

import numpy as np
import numpy.testing as npt

import radarsimpy.processing as proc


def test_ca_cfar():
    """
    This function tests the CA-CFAR algorithm.
    """
    sig = np.ones((2, 32))
    sig[0, 16] = 20
    sig[1, 10] = 30

    ca_cfar = proc.cfar_ca_1d(sig, guard=2, trailing=10, pfa=1e-2, axis=1)

    npt.assert_almost_equal(
        ca_cfar[0, :],
        np.array(
            [
                2.58925412,
                2.58925412,
                2.58925412,
                2.84817953,
                8.02668777,
                8.28561318,
                8.54453859,
                8.803464,
                9.06238941,
                9.32131482,
                9.58024024,
                9.83916565,
                10.09809106,
                10.09809106,
                5.17850824,
                5.17850824,
                5.17850824,
                5.17850824,
                5.17850824,
                10.09809106,
                9.83916565,
                9.58024024,
                9.32131482,
                9.06238941,
                8.803464,
                8.54453859,
                8.28561318,
                8.02668777,
                7.76776235,
                2.58925412,
                2.58925412,
                2.58925412,
            ]
        ),
        decimal=3,
    )
    npt.assert_almost_equal(
        ca_cfar[1, :],
        np.array(
            [
                10.09809106,
                10.09809106,
                10.09809106,
                10.35701647,
                10.61594188,
                10.8748673,
                11.13379271,
                11.39271812,
                4.14280659,
                4.401732,
                4.66065741,
                4.91958282,
                5.17850824,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.42841977,
                12.16949435,
                11.91056894,
                4.14280659,
                3.88388118,
                3.62495577,
                3.36603035,
                3.10710494,
                2.84817953,
                2.58925412,
                2.58925412,
                2.58925412,
            ]
        ),
        decimal=3,
    )

    sig = np.ones((32, 2))
    sig[16, 0] = 20
    sig[10, 1] = 30

    ca_cfar = proc.cfar_ca_1d(sig, guard=2, trailing=10, pfa=1e-2, axis=0)

    npt.assert_almost_equal(
        ca_cfar[:, 0],
        np.array(
            [
                2.58925412,
                2.58925412,
                2.58925412,
                2.84817953,
                8.02668777,
                8.28561318,
                8.54453859,
                8.803464,
                9.06238941,
                9.32131482,
                9.58024024,
                9.83916565,
                10.09809106,
                10.09809106,
                5.17850824,
                5.17850824,
                5.17850824,
                5.17850824,
                5.17850824,
                10.09809106,
                9.83916565,
                9.58024024,
                9.32131482,
                9.06238941,
                8.803464,
                8.54453859,
                8.28561318,
                8.02668777,
                7.76776235,
                2.58925412,
                2.58925412,
                2.58925412,
            ]
        ),
        decimal=3,
    )
    npt.assert_almost_equal(
        ca_cfar[:, 1],
        np.array(
            [
                10.09809106,
                10.09809106,
                10.09809106,
                10.35701647,
                10.61594188,
                10.8748673,
                11.13379271,
                11.39271812,
                4.14280659,
                4.401732,
                4.66065741,
                4.91958282,
                5.17850824,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.68734518,
                12.42841977,
                12.16949435,
                11.91056894,
                4.14280659,
                3.88388118,
                3.62495577,
                3.36603035,
                3.10710494,
                2.84817953,
                2.58925412,
                2.58925412,
                2.58925412,
            ]
        ),
        decimal=3,
    )


def test_os_cfar():
    """
    This function tests the OS-CFAR algorithm.
    """
    sig = np.ones((2, 32))
    sig[0, 16] = 20
    sig[1, 10] = 30

    os_cfar = proc.cfar_os_1d(sig, guard=0, trailing=4, k=6, pfa=1e-2, axis=1)

    npt.assert_almost_equal(
        os_cfar[0, :],
        np.array(
            [
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
            ]
        ),
        decimal=3,
    )
    npt.assert_almost_equal(
        os_cfar[1, :],
        np.array(
            [
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
            ]
        ),
        decimal=3,
    )

    sig = np.ones((32, 2))
    sig[16, 0] = 20
    sig[10, 1] = 30

    os_cfar = proc.cfar_os_1d(sig, guard=0, trailing=4, k=6, pfa=1e-2, axis=0)

    npt.assert_almost_equal(
        os_cfar[:, 0],
        np.array(
            [
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
            ]
        ),
        decimal=3,
    )
    npt.assert_almost_equal(
        os_cfar[:, 1],
        np.array(
            [
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
                5.86979834,
            ]
        ),
        decimal=3,
    )


def _generate_noise_with_target(
    num_samples: int,
    target_idx: int,
    snr_db: float,
    noise_power: float = 1.0,
) -> np.ndarray:
    """
    Generate a 1D signal with noise and a target at a specified SNR.

    :param int num_samples: Number of samples in the signal
    :param int target_idx: Index where the target is located
    :param float snr_db: Signal-to-noise ratio in dB
    :param float noise_power: Noise power (variance)
    :return: Power signal (squared magnitude) with noise and target
    :rtype: numpy.ndarray
    """
    snr_linear = 10 ** (snr_db / 10.0)
    target_power = noise_power * snr_linear

    noise = np.random.exponential(scale=noise_power, size=num_samples)
    noise[target_idx] += target_power

    return noise


def _generate_noise_with_target_2d(
    shape: tuple,
    target_idx: tuple,
    snr_db: float,
    noise_power: float = 1.0,
) -> np.ndarray:
    """
    Generate a 2D signal with noise and a target at a specified SNR.

    :param tuple shape: Shape of the 2D array (rows, cols)
    :param tuple target_idx: Index (row, col) where the target is located
    :param float snr_db: Signal-to-noise ratio in dB
    :param float noise_power: Noise power (variance)
    :return: Power signal (squared magnitude) with noise and target
    :rtype: numpy.ndarray
    """
    snr_linear = 10 ** (snr_db / 10.0)
    target_power = noise_power * snr_linear

    noise = np.random.exponential(scale=noise_power, size=shape)
    noise[target_idx[0], target_idx[1]] += target_power

    return noise


def _measure_detection_probability(
    cfar_func,
    cfar_params: dict,
    num_samples: int,
    target_idx: int,
    snr_db: float,
    num_trials: int = 1000,
    noise_power: float = 1.0,
) -> float:
    """
    Measure detection probability using Monte Carlo simulation.

    :param cfar_func: CFAR function to use (cfar_ca_1d or cfar_os_1d)
    :param dict cfar_params: Parameters for the CFAR function
    :param int num_samples: Number of samples in each trial
    :param int target_idx: Index where the target is located
    :param float snr_db: Signal-to-noise ratio in dB
    :param int num_trials: Number of Monte Carlo trials
    :param float noise_power: Noise power (variance)
    :return: Measured detection probability
    :rtype: float
    """
    detections = 0

    for _ in range(num_trials):
        signal = _generate_noise_with_target(
            num_samples, target_idx, snr_db, noise_power
        )
        threshold = cfar_func(signal, **cfar_params)
        if signal[target_idx] > threshold[target_idx]:
            detections += 1

    return detections / num_trials


def _measure_detection_probability_2d(
    cfar_func,
    cfar_params: dict,
    shape: tuple,
    target_idx: tuple,
    snr_db: float,
    num_trials: int = 1000,
    noise_power: float = 1.0,
) -> float:
    """
    Measure detection probability for 2D CFAR using Monte Carlo simulation.

    :param cfar_func: CFAR function to use (cfar_ca_2d or cfar_os_2d)
    :param dict cfar_params: Parameters for the CFAR function
    :param tuple shape: Shape of the 2D array
    :param tuple target_idx: Index (row, col) where the target is located
    :param float snr_db: Signal-to-noise ratio in dB
    :param int num_trials: Number of Monte Carlo trials
    :param float noise_power: Noise power (variance)
    :return: Measured detection probability
    :rtype: float
    """
    detections = 0

    for _ in range(num_trials):
        signal = _generate_noise_with_target_2d(shape, target_idx, snr_db, noise_power)
        threshold = cfar_func(signal, **cfar_params)
        if signal[target_idx[0], target_idx[1]] > threshold[target_idx[0], target_idx[1]]:
            detections += 1

    return detections / num_trials


def _measure_false_alarm_rate(
    cfar_func,
    cfar_params: dict,
    num_samples: int,
    num_trials: int = 1000,
    noise_power: float = 1.0,
) -> float:
    """
    Measure false alarm rate using Monte Carlo simulation.

    :param cfar_func: CFAR function to use
    :param dict cfar_params: Parameters for the CFAR function
    :param int num_samples: Number of samples in each trial
    :param int num_trials: Number of Monte Carlo trials
    :param float noise_power: Noise power (variance)
    :return: Measured false alarm rate
    :rtype: float
    """
    guard = cfar_params.get("guard", 0)
    trailing = cfar_params.get("trailing", 0)
    edge_cells = guard + trailing

    total_cells = 0
    false_alarms = 0

    for _ in range(num_trials):
        noise = np.random.exponential(scale=noise_power, size=num_samples)
        threshold = cfar_func(noise, **cfar_params)

        valid_region = slice(edge_cells, num_samples - edge_cells)
        false_alarms += np.sum(noise[valid_region] > threshold[valid_region])
        total_cells += num_samples - 2 * edge_cells

    return false_alarms / total_cells


def test_ca_cfar_detection_probability_snr_sweep():
    """
    Test CA-CFAR detection probability across varying SNR levels.

    This test verifies that detection probability increases monotonically
    with SNR and reaches expected values at key SNR points.
    """
    np.random.seed(42)

    num_samples = 128
    target_idx = 64
    pfa = 1e-2
    guard = 2
    trailing = 10

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    snr_values_db = np.array([-5, 0, 5, 10, 15, 20])
    num_trials = 500

    pd_measured = np.zeros(len(snr_values_db))
    for i, snr_db in enumerate(snr_values_db):
        pd_measured[i] = _measure_detection_probability(
            proc.cfar_ca_1d,
            cfar_params,
            num_samples,
            target_idx,
            snr_db,
            num_trials,
        )

    for i in range(len(snr_values_db) - 1):
        assert pd_measured[i] <= pd_measured[i + 1] + 0.05, (
            f"Detection probability should increase with SNR: "
            f"Pd({snr_values_db[i]}dB)={pd_measured[i]:.3f} > "
            f"Pd({snr_values_db[i + 1]}dB)={pd_measured[i + 1]:.3f}"
        )

    assert pd_measured[-1] > 0.9, (
        f"Detection probability at high SNR ({snr_values_db[-1]}dB) should be > 0.9, "
        f"got {pd_measured[-1]:.3f}"
    )

    assert pd_measured[0] < 0.5, (
        f"Detection probability at low SNR ({snr_values_db[0]}dB) should be < 0.5, "
        f"got {pd_measured[0]:.3f}"
    )


def test_ca_cfar_false_alarm_rate():
    """
    Test that CA-CFAR maintains the specified false alarm rate.

    This test verifies that the measured false alarm rate is close to
    the specified Pfa when no target is present.
    """
    np.random.seed(42)

    num_samples = 128
    pfa = 1e-2
    guard = 2
    trailing = 10

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    num_trials = 2000
    measured_pfa = _measure_false_alarm_rate(
        proc.cfar_ca_1d, cfar_params, num_samples, num_trials
    )

    tolerance = 0.5
    assert abs(measured_pfa - pfa) / pfa < tolerance, (
        f"Measured Pfa ({measured_pfa:.4f}) differs from specified Pfa ({pfa:.4f}) "
        f"by more than {tolerance * 100}%"
    )


def test_os_cfar_detection_probability_snr_sweep():
    """
    Test OS-CFAR detection probability across varying SNR levels.

    This test verifies that detection probability increases monotonically
    with SNR and reaches expected values at key SNR points.
    """
    np.random.seed(42)

    num_samples = 128
    target_idx = 64
    pfa = 1e-2
    guard = 2
    trailing = 10
    k = 15

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "k": k,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    snr_values_db = np.array([-5, 0, 5, 10, 15, 20])
    num_trials = 500

    pd_measured = np.zeros(len(snr_values_db))
    for i, snr_db in enumerate(snr_values_db):
        pd_measured[i] = _measure_detection_probability(
            proc.cfar_os_1d,
            cfar_params,
            num_samples,
            target_idx,
            snr_db,
            num_trials,
        )

    for i in range(len(snr_values_db) - 1):
        assert pd_measured[i] <= pd_measured[i + 1] + 0.05, (
            f"Detection probability should increase with SNR: "
            f"Pd({snr_values_db[i]}dB)={pd_measured[i]:.3f} > "
            f"Pd({snr_values_db[i + 1]}dB)={pd_measured[i + 1]:.3f}"
        )

    assert pd_measured[-1] > 0.9, (
        f"Detection probability at high SNR ({snr_values_db[-1]}dB) should be > 0.9, "
        f"got {pd_measured[-1]:.3f}"
    )

    assert pd_measured[0] < 0.5, (
        f"Detection probability at low SNR ({snr_values_db[0]}dB) should be < 0.5, "
        f"got {pd_measured[0]:.3f}"
    )


def test_os_cfar_false_alarm_rate():
    """
    Test that OS-CFAR maintains the specified false alarm rate.

    This test verifies that the measured false alarm rate is close to
    the specified Pfa when no target is present.
    """
    np.random.seed(42)

    num_samples = 128
    pfa = 1e-2
    guard = 2
    trailing = 10
    k = 15

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "k": k,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    num_trials = 2000
    measured_pfa = _measure_false_alarm_rate(
        proc.cfar_os_1d, cfar_params, num_samples, num_trials
    )

    tolerance = 0.5
    assert abs(measured_pfa - pfa) / pfa < tolerance, (
        f"Measured Pfa ({measured_pfa:.4f}) differs from specified Pfa ({pfa:.4f}) "
        f"by more than {tolerance * 100}%"
    )


def test_ca_cfar_2d_detection_probability():
    """
    Test 2D CA-CFAR detection probability across varying SNR levels.

    This test verifies that 2D CA-CFAR detection probability increases
    with SNR for range-Doppler map processing.
    """
    np.random.seed(42)

    shape = (32, 32)
    target_idx = (16, 16)
    pfa = 1e-2
    guard = [2, 2]
    trailing = [4, 4]

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "pfa": pfa,
        "detector": "squarelaw",
    }

    snr_values_db = np.array([0, 10, 20])
    num_trials = 300

    pd_measured = np.zeros(len(snr_values_db))
    for i, snr_db in enumerate(snr_values_db):
        pd_measured[i] = _measure_detection_probability_2d(
            proc.cfar_ca_2d,
            cfar_params,
            shape,
            target_idx,
            snr_db,
            num_trials,
        )

    for i in range(len(snr_values_db) - 1):
        assert pd_measured[i] <= pd_measured[i + 1] + 0.05, (
            f"2D CA-CFAR: Detection probability should increase with SNR: "
            f"Pd({snr_values_db[i]}dB)={pd_measured[i]:.3f} > "
            f"Pd({snr_values_db[i + 1]}dB)={pd_measured[i + 1]:.3f}"
        )

    assert pd_measured[-1] > 0.9, (
        f"2D CA-CFAR: Detection probability at high SNR ({snr_values_db[-1]}dB) "
        f"should be > 0.9, got {pd_measured[-1]:.3f}"
    )


def test_os_cfar_2d_detection_probability():
    """
    Test 2D OS-CFAR detection probability across varying SNR levels.

    This test verifies that 2D OS-CFAR detection probability increases
    with SNR for range-Doppler map processing.
    """
    np.random.seed(42)

    shape = (32, 32)
    target_idx = (16, 16)
    pfa = 1e-2
    guard = [2, 2]
    trailing = [4, 4]
    tg_sum = np.array(guard) + np.array(trailing)
    t_num = (2 * tg_sum[0] + 1) * (2 * tg_sum[1] + 1)
    g_num = (2 * guard[0] + 1) * (2 * guard[1] + 1)
    n_cells = t_num - g_num
    k = int(0.75 * n_cells)

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "k": k,
        "pfa": pfa,
        "detector": "squarelaw",
    }

    snr_values_db = np.array([0, 10, 20])
    num_trials = 300

    pd_measured = np.zeros(len(snr_values_db))
    for i, snr_db in enumerate(snr_values_db):
        pd_measured[i] = _measure_detection_probability_2d(
            proc.cfar_os_2d,
            cfar_params,
            shape,
            target_idx,
            snr_db,
            num_trials,
        )

    for i in range(len(snr_values_db) - 1):
        assert pd_measured[i] <= pd_measured[i + 1] + 0.05, (
            f"2D OS-CFAR: Detection probability should increase with SNR: "
            f"Pd({snr_values_db[i]}dB)={pd_measured[i]:.3f} > "
            f"Pd({snr_values_db[i + 1]}dB)={pd_measured[i + 1]:.3f}"
        )

    assert pd_measured[-1] > 0.9, (
        f"2D OS-CFAR: Detection probability at high SNR ({snr_values_db[-1]}dB) "
        f"should be > 0.9, got {pd_measured[-1]:.3f}"
    )


def test_cfar_detection_probability_comparison():
    """
    Compare CA-CFAR and OS-CFAR detection probability at the same SNR.

    This test verifies that both algorithms achieve similar detection
    performance under identical conditions.
    """
    np.random.seed(42)

    num_samples = 128
    target_idx = 64
    pfa = 1e-2
    guard = 2
    trailing = 10
    snr_db = 10
    num_trials = 500

    ca_cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    os_cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "k": 15,
        "pfa": pfa,
        "axis": 0,
        "detector": "squarelaw",
    }

    pd_ca = _measure_detection_probability(
        proc.cfar_ca_1d,
        ca_cfar_params,
        num_samples,
        target_idx,
        snr_db,
        num_trials,
    )

    pd_os = _measure_detection_probability(
        proc.cfar_os_1d,
        os_cfar_params,
        num_samples,
        target_idx,
        snr_db,
        num_trials,
    )

    assert abs(pd_ca - pd_os) < 0.15, (
        f"CA-CFAR and OS-CFAR detection probabilities should be similar: "
        f"Pd_CA={pd_ca:.3f}, Pd_OS={pd_os:.3f}"
    )


def test_cfar_linear_detector_detection_probability():
    """
    Test CFAR detection probability with linear detector.

    This test verifies that the linear detector mode also produces
    expected detection probability behavior.
    """
    np.random.seed(42)

    num_samples = 128
    target_idx = 64
    pfa = 1e-2
    guard = 2
    trailing = 10

    cfar_params = {
        "guard": guard,
        "trailing": trailing,
        "pfa": pfa,
        "axis": 0,
        "detector": "linear",
    }

    snr_values_db = np.array([5, 15])
    num_trials = 500

    pd_measured = np.zeros(len(snr_values_db))
    for i, snr_db in enumerate(snr_values_db):
        signal = np.zeros(num_samples)
        detections = 0
        for _ in range(num_trials):
            noise = np.abs(np.random.randn(num_samples))
            snr_linear = 10 ** (snr_db / 10.0)
            signal = noise.copy()
            signal[target_idx] += np.sqrt(snr_linear)
            threshold = proc.cfar_ca_1d(signal, **cfar_params)
            if signal[target_idx] > threshold[target_idx]:
                detections += 1
        pd_measured[i] = detections / num_trials

    assert pd_measured[1] > pd_measured[0], (
        f"Linear detector: Detection probability should increase with SNR: "
        f"Pd({snr_values_db[0]}dB)={pd_measured[0]:.3f}, "
        f"Pd({snr_values_db[1]}dB)={pd_measured[1]:.3f}"
    )
