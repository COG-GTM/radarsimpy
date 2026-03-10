"""
System level test for MTI (Moving Target Indication) filters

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


def test_mti_2pulse_basic():
    """
    Test that the 2-pulse MTI filter suppresses constant (stationary) clutter
    to zero and produces the correct output shape.
    """
    data = np.ones((2, 4, 8))
    result = proc.mti_2pulse(data)

    assert result.shape == (2, 3, 8)
    npt.assert_almost_equal(result, np.zeros((2, 3, 8)))


def test_mti_3pulse_basic():
    """
    Test that the 3-pulse MTI filter suppresses constant (stationary) clutter
    to zero and produces the correct output shape.
    """
    data = np.ones((2, 4, 8))
    result = proc.mti_3pulse(data)

    assert result.shape == (2, 2, 8)
    npt.assert_almost_equal(result, np.zeros((2, 2, 8)))


def test_mti_2pulse_moving_target():
    """
    Test that the 2-pulse MTI filter preserves energy from a moving target
    with a linearly increasing phase shift across pulses.
    """
    channels = 2
    pulses = 8
    adc_samples = 16
    fd = 0.1  # normalized Doppler frequency

    data = np.zeros((channels, pulses, adc_samples), dtype=complex)
    range_profile = np.ones(adc_samples)

    for ch in range(channels):
        for pulse in range(pulses):
            data[ch, pulse, :] = (
                np.exp(1j * 2 * np.pi * fd * pulse) * range_profile
            )

    result = proc.mti_2pulse(data)

    assert result.shape == (channels, pulses - 1, adc_samples)
    npt.assert_array_less(0, np.abs(result).max())


def test_mti_3pulse_moving_target():
    """
    Test that the 3-pulse MTI filter preserves energy from a moving target
    with a linearly increasing phase shift across pulses.
    """
    channels = 2
    pulses = 8
    adc_samples = 16
    fd = 0.1  # normalized Doppler frequency

    data = np.zeros((channels, pulses, adc_samples), dtype=complex)
    range_profile = np.ones(adc_samples)

    for ch in range(channels):
        for pulse in range(pulses):
            data[ch, pulse, :] = (
                np.exp(1j * 2 * np.pi * fd * pulse) * range_profile
            )

    result = proc.mti_3pulse(data)

    assert result.shape == (channels, pulses - 2, adc_samples)
    npt.assert_array_less(0, np.abs(result).max())


def test_mti_2pulse_clutter_suppression():
    """
    Test that the 2-pulse MTI filter suppresses the DC (zero-Doppler) clutter
    component, leaving only the moving target signal. The mean across pulses
    of the filtered output should be close to zero for the clutter component.
    """
    channels = 1
    pulses = 16
    adc_samples = 8
    fd = 0.2  # normalized Doppler frequency

    # Large stationary clutter + small moving target
    clutter = 100.0 * np.ones((channels, pulses, adc_samples))
    moving = np.zeros((channels, pulses, adc_samples), dtype=complex)
    for pulse in range(pulses):
        moving[0, pulse, :] = np.exp(1j * 2 * np.pi * fd * pulse)

    data = clutter + moving
    result = proc.mti_2pulse(data)

    # The mean across the pulse axis of the filtered output should be
    # close to zero (clutter removed)
    mean_across_pulses = np.mean(result, axis=1)
    npt.assert_almost_equal(np.abs(mean_across_pulses), 0, decimal=0)

    # Moving target energy should remain
    npt.assert_array_less(0, np.abs(result).max())


def test_mti_3pulse_clutter_suppression():
    """
    Test that the 3-pulse MTI filter suppresses both constant and
    linearly-varying clutter components.
    """
    channels = 1
    pulses = 16
    adc_samples = 8
    fd = 0.2  # normalized Doppler frequency

    # Constant clutter + linearly-varying clutter + moving target
    clutter_const = 100.0 * np.ones((channels, pulses, adc_samples))
    clutter_linear = np.zeros((channels, pulses, adc_samples))
    for pulse in range(pulses):
        clutter_linear[0, pulse, :] = 5.0 * pulse

    moving = np.zeros((channels, pulses, adc_samples), dtype=complex)
    for pulse in range(pulses):
        moving[0, pulse, :] = np.exp(1j * 2 * np.pi * fd * pulse)

    data = clutter_const + clutter_linear + moving
    result = proc.mti_3pulse(data)

    # Apply the 3-pulse filter to clutter alone — both constant and linear
    # components should be completely suppressed
    clutter_only = clutter_const + clutter_linear
    clutter_result = proc.mti_3pulse(clutter_only)
    npt.assert_almost_equal(clutter_result, 0, decimal=5)

    # Moving target energy should remain in the combined result
    npt.assert_array_less(0, np.abs(result).max())


def test_mti_2pulse_single_channel():
    """
    Test that the 2-pulse MTI filter works correctly with a single channel
    and produces the expected output shape.
    """
    data = np.ones((1, 6, 4))
    result = proc.mti_2pulse(data)

    assert result.shape == (1, 5, 4)
    npt.assert_almost_equal(result, np.zeros((1, 5, 4)))


def test_mti_3pulse_single_channel():
    """
    Test that the 3-pulse MTI filter works correctly with a single channel
    and produces the expected output shape.
    """
    data = np.ones((1, 6, 4))
    result = proc.mti_3pulse(data)

    assert result.shape == (1, 4, 4)
    npt.assert_almost_equal(result, np.zeros((1, 4, 4)))


def test_mti_2pulse_complex_data():
    """
    Test that the 2-pulse MTI filter works correctly with complex-valued
    input data.
    """
    rng = np.random.default_rng(42)
    data = rng.standard_normal((2, 5, 6)) + 1j * rng.standard_normal(
        (2, 5, 6)
    )

    result = proc.mti_2pulse(data)

    assert result.shape == (2, 4, 6)
    assert np.iscomplexobj(result)

    # Manually verify: result[:, k, :] = data[:, k+1, :] - data[:, k, :]
    expected = data[:, 1:, :] - data[:, :-1, :]
    npt.assert_almost_equal(result, expected)


def test_mti_3pulse_complex_data():
    """
    Test that the 3-pulse MTI filter works correctly with complex-valued
    input data.
    """
    rng = np.random.default_rng(42)
    data = rng.standard_normal((2, 5, 6)) + 1j * rng.standard_normal(
        (2, 5, 6)
    )

    result = proc.mti_3pulse(data)

    assert result.shape == (2, 3, 6)
    assert np.iscomplexobj(result)

    # Manually verify: second-order difference
    first_diff = data[:, 1:, :] - data[:, :-1, :]
    expected = first_diff[:, 1:, :] - first_diff[:, :-1, :]
    npt.assert_almost_equal(result, expected)
