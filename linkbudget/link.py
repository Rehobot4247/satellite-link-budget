"""Received power, noise and margin for a downlink."""
from dataclasses import dataclass

import numpy as np

BOLTZMANN_DBM = -198.599  # dBm per hertz per kelvin
REFERENCE_TEMP_K = 290.0


def free_space_loss_db(distance_km, frequency_hz):
    """Signal spreading loss between two points with a clear path."""
    return 20 * np.log10(distance_km) + 20 * np.log10(frequency_hz / 1e6) + 32.4478


def mismatch_loss_db(antenna_ohm, cable_ohm):
    """Signal lost to reflection when antenna and cable impedances differ."""
    reflection = (antenna_ohm - cable_ohm) / (antenna_ohm + cable_ohm)
    return -10 * np.log10(1 - reflection**2)


@dataclass(frozen=True)
class Transmitter:
    frequency_hz: float
    eirp_dbm: float  # transmit power plus antenna gain


@dataclass(frozen=True)
class GroundStation:
    """Receive chain in signal order: antenna, amplifier (LNA), cable, receiver."""
    antenna_gain_dbi: float
    antenna_temp_k: float
    lna_gain_db: float
    lna_noise_figure_db: float
    cable_loss_db: float
    receiver_noise_figure_db: float
    bandwidth_hz: float

    @property
    def system_temp_k(self):
        """Total noise temperature at the antenna output (Friis formula)."""
        lna_temp = REFERENCE_TEMP_K * (10 ** (self.lna_noise_figure_db / 10) - 1)
        # A passive cable at 290 K in front of the receiver adds its loss to the noise figure.
        after_lna_nf = self.cable_loss_db + self.receiver_noise_figure_db
        after_lna_temp = REFERENCE_TEMP_K * (10 ** (after_lna_nf / 10) - 1)
        return self.antenna_temp_k + lna_temp + after_lna_temp / 10 ** (self.lna_gain_db / 10)

    @property
    def noise_dbm(self):
        return BOLTZMANN_DBM + 10 * np.log10(self.system_temp_k) + 10 * np.log10(self.bandwidth_hz)


@dataclass(frozen=True)
class LinkResult:
    path_loss_db: np.ndarray
    received_dbm: np.ndarray
    noise_dbm: float
    cn_db: np.ndarray  # carrier-to-noise ratio
    margin_db: np.ndarray


def link_budget(transmitter, station, distance_km, required_cn_db, other_losses_db=0.0):
    """Margin above the carrier-to-noise ratio the receiver needs."""
    loss = free_space_loss_db(distance_km, transmitter.frequency_hz)
    received = transmitter.eirp_dbm - loss - other_losses_db + station.antenna_gain_dbi
    cn = received - station.noise_dbm
    return LinkResult(loss, received, station.noise_dbm, cn, cn - required_cn_db)
