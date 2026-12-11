"""Dynamic multi-signal decoding for overlapping molecular channels.

This module maintains channel-wise prediction states, estimates bits under
interference, and detects newly emerging signals when residual errors become
abnormal.
"""

import numpy as np
from sklearn.metrics import mean_squared_error
from itertools import product
import csv
import uuid
import copy
from collections import deque
import warnings
import multiprocessing as mp
import sys
import shutil
from pathlib import Path

from ..models import yRxData, ChanneModel_Rx
from ..mcutils import TProbAnomalyDetector, Plotter, logger, BinaryUtils
from ..viterbi import hypothesis_extended_viterbi_decode
from ..config import Settings
from .signal_processor import SignalProcessor
from .stationary_detector import StationaryProcessor



class ChannelPredictionItem:
    """Track one channel's decoded bits and running waveform prediction.

    Attributes:
        id (int): Instance identifier used in logs.
        prev_state_id (str | None): Saved decoder state used for rollback.
    """

    next_id = 0

    def __init__(self, chnl_info: ChanneModel_Rx, start_pos, yRx_len):
        """Create a prediction state for one estimated receive channel.

        Args:
            chnl_info (ChanneModel_Rx): Fitted channel template.
            start_pos (int): Starting sample index for waveform synthesis.
            yRx_len (int): Length of the full received signal buffer.
        """

        self.id = ChannelPredictionItem.next_id
        ChannelPredictionItem.next_id += 1

        self.__chnl_info = chnl_info
        self.__interval = chnl_info.interval
        self.__start_pos = start_pos
        self.__bits = ''
        self.__abnormal_detector = TProbAnomalyDetector()
        logger.log(f"[ChannelPredictionItem#{self.id}] Initialized with channel_model={chnl_info.id}")

        self.__pred_end = start_pos
        self.__pred = np.zeros(yRx_len, dtype=np.float64)

        self.prev_state_id = None

    def reset_abnormal_detector(self):
        """Clear the channel-specific anomaly history."""
        self.__abnormal_detector.reset()
        logger.log(f"[ChannelPredictionItem#{self.id}] Abnormal detector reset")

    def generate_bit_waveform(self, bit):
        """Delegate waveform generation to the underlying channel model."""
        return self.__chnl_info.generate_bit_waveform(bit)

    @property
    def n_preamble(self) -> int:
        return self.__chnl_info.n_preamble

    @property
    def preamble_bits(self) -> str:
        return self.__chnl_info.preamble_bits

    @property
    def pred(self) -> np.ndarray:
        return self.__pred

    @property
    def bits(self) -> str:
        return self.__bits

    @property
    def interval(self) -> int:
        return self.__interval

    @property
    def pred_end(self) -> int:
        return self.__pred_end

    @property
    def start_pos(self) -> int:
        return self.__start_pos

    @pred_end.setter
    def pred_end(self, value: int):
        self.__pred_end = value

    def add_err(self, error: float):
        """Append one reconstruction error sample to the anomaly detector."""
        self.__abnormal_detector.add(error)

    def detect_err(self, error):
        """Score an error sample and report whether it looks abnormal."""
        is_abnormal, kl_value = self.__abnormal_detector.detect(error)

        # if not is_abnormal:
        #     self.__abnormal_detector.add(error)

        return is_abnormal, kl_value

    def update_bit(self, bit):
        """Append one decoded bit and extend the predicted waveform.

        Args:
            bit (int): Newly decoded bit value.

        Returns:
            bool: Always returns True after the prediction state is updated.

        Raises:
            AssertionError: If `bit` is not 0 or 1.
        """

        assert (bit in [0, 1]), "bit must be 0 or 1"

        self.__bits += str(bit)
        bit_wave = self.__chnl_info.generate_bit_waveform(bit)
        # Truncate the bit waveform tail when it would write past the end of
        # the prediction buffer.  This is necessary because sig_end can be
        # larger than interval (sig_end = interval * 3 + 1 by default), and
        # the decode-loop skip guard only checks pred_end + interval.
        end_pos = self.__pred_end + len(bit_wave)
        if end_pos > len(self.__pred):
            bit_wave = bit_wave[:len(self.__pred) - self.__pred_end]
        if len(bit_wave) > 0:
            self.__pred[self.__pred_end:self.__pred_end + len(bit_wave)] += bit_wave
        self.__pred_end += self.__interval

        return True

    def generate_waveform_from_bits(self, bit_sequence: str) -> np.ndarray:
        """Generate a waveform prediction for an arbitrary bit sequence.

        Args:
            bit_sequence (str): Bit sequence to synthesize from the channel
                template.

        Returns:
            numpy.ndarray: Predicted waveform aligned to the full receive
            buffer.
        """
        new_wave = np.zeros_like(self.__pred)
        current_pos = self.__start_pos
        for bit_char in bit_sequence:
            bit = int(bit_char)
            assert bit in ('0', '1', 0 ,1), f"Invalid bit value: {bit}"
            bit_wave = self.__chnl_info.generate_bit_waveform(bit)
            wave_length = len(bit_wave)
            end_pos = current_pos + wave_length
            if current_pos >= len(new_wave):
                break
            if end_pos > len(new_wave):
                bit_wave = bit_wave[:len(new_wave) - current_pos]
                end_pos = len(new_wave)
            new_wave[current_pos:end_pos] += bit_wave
            current_pos += self.__interval
            if current_pos >= len(new_wave):
                break

        return new_wave

    def seed_known_prefix(self, bit_sequence: str):
        """Insert known synchronization bits into the prediction state.

        Dynamically discovered channels are located by a known preamble/check
        prefix.  Once the channel is accepted, those bits should anchor the
        channel state instead of being decoded again under heavy overlap.
        """
        for bit_char in bit_sequence:
            self.update_bit(int(bit_char))


class DynamicDecoder:
    """Decode overlapping channels while detecting newly appearing signals.

    The decoder iteratively estimates the next bit for each active channel,
    monitors residual errors for anomalies, and fits new channels when the
    current explanation of the received signal is insufficient.

    Attributes:
        id (int): Instance identifier used in logs.
        chnl_pred_list (list[ChannelPredictionItem]): Active channel states.
        signal_processor (SignalProcessor): Residual preprocessing helper.
        stationary_processor (StationaryProcessor): New-signal estimator.
    """

    next_id = 0
    MAX_TEMP_STATES = 50

    def __init__(self, yRx, chnl_info_list: list[ChanneModel_Rx],
                 generator=None, keypoint_method=None, start_pos_list=None,
                 detect_new_signals=True, energy_scorer=None):
        """Initialize the decoder from a received signal and fitted channels.

        Args:
            yRx (yRxData | numpy.ndarray | list): Received signal to decode.
            chnl_info_list (list[ChanneModel_Rx]): Initial fitted channels.
            generator (list[list[int]] | None): Optional convolutional code
                generator matrix used for extended hypothesis decoding.
            keypoint_method (str | None): Keypoint optimisation method used by
                the internal ``StationaryProcessor`` for new-signal channel
                estimation.  When ``None`` the default defined in
                ``Settings.KEYPOINT_METHOD`` is used.  Allowed values:
                ``Settings.EXHAUSTIVE``, ``Settings.GOLDEN_SECTION``,
                ``Settings.ALTERNATING``.
            start_pos_list (list[int] | None): Exact global start positions for
                the initial channels.  Defaults to zero for backward
                compatibility.
            detect_new_signals (bool): Whether anomaly-driven channel
                discovery and rollback are enabled.

        Raises:
            TypeError: If `yRx` is not a supported signal container.
        """

        self.id = DynamicDecoder.next_id
        DynamicDecoder.next_id += 1

        logger.log(f"[DynamicDecoder#{self.id}] Initialized "
                   f"(keypoint_method={keypoint_method})")

        if not chnl_info_list:
            raise ValueError("chnl_info_list must contain at least one channel")

        self.chnl_pred_list = []
        self.signal_processor = SignalProcessor()
        self.energy_scorer = energy_scorer
        self.stationary_processor = StationaryProcessor(
            n_preamble=chnl_info_list[0].n_preamble,
            keypoint_method=keypoint_method,
            energy_scorer=energy_scorer,
        )
        if generator is not None:
            self.generator = generator

        self.__temp_states = deque(maxlen=self.MAX_TEMP_STATES)
        self.__perm_states = {}
        self._status_active = False
        self._last_decode_progress = -1
        self._last_new_signal_progress = -1
        self._stdout_is_tty = bool(getattr(sys.stdout, "isatty", lambda: False)())
        self.detect_new_signals = bool(detect_new_signals)

        if isinstance(yRx, list):
            len_yRx = len(yRx)
            self.yRx = np.array(yRx)
        elif isinstance(yRx, yRxData):
            len_yRx = len(yRx.yRxData)
            self.yRx = yRx.yRxData
        elif isinstance(yRx, np.ndarray):
            len_yRx = len(yRx)
            self.yRx = yRx
        else:
            raise TypeError("yRx must be a list, yRxData instance, or numpy array")

        if start_pos_list is None:
            start_pos_list = [0] * len(chnl_info_list)
        if len(start_pos_list) != len(chnl_info_list):
            raise ValueError(
                "start_pos_list must have the same length as chnl_info_list"
            )

        for item, start_pos in zip(chnl_info_list, start_pos_list):
            start_pos = int(start_pos)
            if start_pos < 0:
                raise ValueError("channel start positions must be non-negative")
            self.chnl_pred_list.append(
                ChannelPredictionItem(item, start_pos, len_yRx)
            )

    def _log(self, message, level="INFO"):
        """Write a decoder-scoped message to the shared logger."""
        logger.log(f"[DynamicDecoder#{self.id}] {message}", level=level)

    def _print(self, message):
        """Print a console message without corrupting the progress line."""
        if self._status_active:
            sys.stdout.write("\n")
            sys.stdout.flush()
            self._status_active = False
        print(f"[DynamicDecoder#{self.id}] {message}")

    @staticmethod
    def _progress_bar(current, total, width=24):
        """Render a compact ASCII progress bar."""
        total = max(total, 1)
        current = min(max(current, 0), total)
        filled = int(width * current / total)
        return "#" * filled + "-" * (width - filled)

    def _render_status(self, message):
        """Render a single-line live status message when stdout is interactive."""
        if Settings.DECODER_PROGRESS_FORCE_PRINT:
            print(message)
            self._status_active = False
            return
        if not self._stdout_is_tty:
            return
        columns = max(40, shutil.get_terminal_size((80, 20)).columns)
        safe_message = message[: max(1, columns - 1)]
        sys.stdout.write("\r" + safe_message.ljust(max(1, columns - 1)))
        sys.stdout.flush()
        self._status_active = True

    def _clear_status(self):
        """Clear the current live status line."""
        if self._status_active and self._stdout_is_tty:
            columns = max(40, shutil.get_terminal_size((80, 20)).columns)
            sys.stdout.write("\r" + (" " * max(1, columns - 1)) + "\r")
            sys.stdout.flush()
        self._status_active = False

    def _update_decode_progress(self, t, signal_num, channel_id=None, err=None, probability=None, abnormal=None):
        """Refresh the main decoding progress display."""
        total = max(len(self.yRx) - 1, 1)
        progress = int((min(t, total) / total) * 100)
        if Settings.DECODER_PROGRESS_FORCE_PRINT:
            step = max(1, int(Settings.DECODER_PROGRESS_PRINT_STEP))
            progress = (progress // step) * step
        if progress == self._last_decode_progress and t != total:
            return
        self._last_decode_progress = progress
        bar = self._progress_bar(t, total)
        details = f"signals={signal_num} t={t}/{total}"
        self._render_status(
            f"[DynamicDecoder#{self.id}] Decoding [{bar}] {progress:3d}% | {details}"
        )

    def _update_new_signal_progress(self, current, total):
        """Refresh the progress display for new-signal estimation."""
        total = max(int(total), 1)
        progress = int((min(current, total) / total) * 100)
        if Settings.DECODER_PROGRESS_FORCE_PRINT:
            step = max(1, int(Settings.DECODER_PROGRESS_PRINT_STEP))
            progress = (progress // step) * step
        if progress == self._last_new_signal_progress and current != total:
            return
        self._last_new_signal_progress = progress
        bar = self._progress_bar(current, total)
        self._render_status(
            f"[DynamicDecoder#{self.id}] Estimating new signal [{bar}] {progress:3d}% | combinations={current}/{total}"
        )

    def save_state(self, time_ptr, permanent=False, tag=None) -> str:
        """Snapshot the current decoder state for later recovery.

        Args:
            time_ptr (int): Current decode time pointer.
            permanent (bool): Whether to save the state permanently.
            tag (str | None): Optional custom state identifier.

        Returns:
            str: Identifier of the saved state.
        """
        state_id = tag or f"state_{uuid.uuid4().hex[:16]}"
        state_snapshot = {
            "id": state_id,
            "is_permanent": permanent,
            "time_ptr": time_ptr,
            "chnl_pred_states": copy.deepcopy(self.chnl_pred_list)
        }

        self._log(f"Saving {'permanent' if permanent else 'temporary'} state {state_id} at t={time_ptr}")
        for chnl in state_snapshot["chnl_pred_states"]:
            self._log(f"State {state_id}: channel={chnl.id}, bits={chnl.bits}, pred_end={chnl.pred_end}")

        if permanent:
            self.__perm_states[state_id] = state_snapshot
            self._log(f"Saved permanent state {state_id} with {len(self.chnl_pred_list)} channels")
        else:
            self.__temp_states.append(state_snapshot)
            self._log(f"Saved temporary state {state_id} with {len(self.chnl_pred_list)} channels")
        return state_id

    def restore_state(self, state_id: str):
        """Restore a previously saved temporary or permanent state.

        Args:
            state_id (str): Identifier of the saved state.

        Returns:
            int | None: Restored decode time pointer, or None if the state does
            not exist.
        """
        state = next((s for s in self.__temp_states if s["id"] == state_id), None)
        if not state:
            state = self.__perm_states.get(state_id)
        if not state:
            warnings.warn(f"State {state_id} not found in saved states")
            self._log(f"State {state_id} was not found", level="WARNING")
            return None

        self.chnl_pred_list = copy.deepcopy(state["chnl_pred_states"])

        self._log(f"Restoring state {state_id} at t={state['time_ptr']}")
        for chnl in self.chnl_pred_list:
            self._log(f"Restored state {state_id}: channel={chnl.id}, bits={chnl.bits}, pred_end={chnl.pred_end}")

        self._log(f"Restored state {state_id} with {len(self.chnl_pred_list)} channels")

        return state["time_ptr"]

    def delete_state(self, state_id: str):
        """Delete a saved decoder snapshot."""
        for i, state in enumerate(self.__temp_states):
            if state["id"] == state_id:
                new_temp_states = deque(maxlen=self.MAX_TEMP_STATES)
                for s in self.__temp_states:
                    if s["id"] != state_id:
                        new_temp_states.append(s)
                self.__temp_states = new_temp_states
                self._log(f"Deleted temporary state {state_id}")
                return

        if state_id in self.__perm_states:
            del self.__perm_states[state_id]
            self._log(f"Deleted permanent state {state_id}")
            return

        self._log(f"State {state_id} was not found for deletion", level="WARNING")

    def _estimate_bits(self, chnl: ChannelPredictionItem, need_guess_bits_chnl: dict):
        """Estimate the next bit by testing combinations of overlapping channels."""
        keys = list(need_guess_bits_chnl.keys())
        value_lists = [need_guess_bits_chnl[key] for key in keys]

        all_chnl_waveform = np.zeros_like(self.yRx, dtype=np.float64)

        for chnl_item in self.chnl_pred_list:
            all_chnl_waveform += chnl_item.pred

        best_mse = float('inf')
        best_bit = None

        for combination in product(*value_lists):
            chnl_bits_waveform = all_chnl_waveform.copy()
            invalid_combination = False
            for i in range(len(keys)):
                _tmp_chnl = keys[i]
                _tmp_bits_list = combination[i]

                for index, _bit in enumerate(_tmp_bits_list):
                    if _bit not in [0, 1]:
                        raise ValueError("Combination elements must be 0 or 1")
                    _bit_wave = _tmp_chnl.generate_bit_waveform(_bit)
                    _chnl_pred_end = _tmp_chnl.pred_end + index * _tmp_chnl.interval
                    end_pos = _chnl_pred_end + len(_bit_wave)

                    if _chnl_pred_end < 0 or _chnl_pred_end >= len(chnl_bits_waveform) or end_pos > len(chnl_bits_waveform):
                        invalid_combination = True
                        break
                    chnl_bits_waveform[_chnl_pred_end: end_pos] += _bit_wave
                if invalid_combination:
                    break

            if invalid_combination:
                continue

            for _bit in [0, 1]:
                _bit_wave = chnl.generate_bit_waveform(_bit)
                _chnl_mse_end = chnl.pred_end + chnl.interval

                if chnl.pred_end < 0 or _chnl_mse_end > len(chnl_bits_waveform):
                    continue
                y_true_segment = self.yRx[chnl.pred_end:_chnl_mse_end]
                y_pred_segment = (
                    chnl_bits_waveform[chnl.pred_end:_chnl_mse_end]
                    + _bit_wave[:chnl.interval]
                )

                if len(y_true_segment)!= len(y_pred_segment):
                    self._print(
                        "Array length mismatch detected "
                        f"(channel={chnl.id}, bit={_bit}, pred_end={chnl.pred_end}, "
                        f"mse_end={_chnl_mse_end}, bit_wave_len={len(_bit_wave)}, "
                        f"y_true_len={len(y_true_segment)}, y_pred_len={len(y_pred_segment)}, "
                        f"interval={chnl.interval})"
                    )
                    assert(len(y_true_segment) == len(y_pred_segment))

                mse = mean_squared_error(y_true_segment, y_pred_segment)
                if mse < best_mse:
                    best_mse = mse
                    best_bit = _bit

        if best_bit is None:
            return -1, -1
        return best_bit, best_mse

    def _detect_new_signal(self, abnorml_t, state_id=None, extend_decode_num=None):
        """Try to explain abnormal residuals by fitting an additional channel.

        Args:
            abnorml_t (int): Residual anomaly position.
            state_id (str | None): Saved state to associate with the new
                channel.
            extend_decode_num (int): Number of extra bits used when extending
                channel hypotheses.

        Returns:
            bool: True if a new channel is detected successfully, otherwise
            False.
        """
        if extend_decode_num is None:
            extend_decode_num = Settings.DEFAULT_EXTENDED_BITS_NUM
        self._last_new_signal_progress = -1
        chnl_extended_bits_list = []
        all_chnl_waveform = np.zeros_like(self.yRx, dtype=np.float64)

        for index in range(len(self.chnl_pred_list)):
            all_chnl_waveform += self.chnl_pred_list[index].pred
            _bits_list = hypothesis_extended_viterbi_decode(
                self.chnl_pred_list[index].bits,
                self.generator,
                extend_decode_num=extend_decode_num,
                premble_num=self.chnl_pred_list[index].n_preamble
            )
            chnl_extended_bits_list.append(_bits_list)
            self._log(f"Extended bit hypotheses: {len(_bits_list)} candidates")

        logger.save_temp_file(all_chnl_waveform)

        if (
            Settings.RESIDUAL_NEW_SIGNAL_DETECTION_ENABLED
            and Settings.RESIDUAL_LOOKBACK_SEARCH_ENABLED
        ):
            search_starts = self._new_signal_search_starts(
                abnorml_t,
                all_chnl_waveform,
            )
            if not search_starts:
                search_starts = [abnorml_t]
        else:
            if (
                Settings.RESIDUAL_NEW_SIGNAL_DETECTION_ENABLED
                and Settings.RESIDUAL_LOOKBACK_ON_FAILURE_ENABLED
                and len(self.chnl_pred_list)
                >= Settings.RESIDUAL_SYNC_START_MIN_KNOWN_CHANNELS
            ):
                search_starts = self._new_signal_search_starts(
                    abnorml_t,
                    all_chnl_waveform,
                )
                if not search_starts:
                    search_starts = [abnorml_t]
            else:
                search_starts = [abnorml_t]
        total_combinations = np.prod([len(bits) for bits in chnl_extended_bits_list])
        all_detection_candidates = []
        workers = Settings.PROCESSING_MULTI_PROCESSING_NUM
        single_process = workers == 1 or total_combinations <= workers * 2
        for search_start in search_starts:
            mode = "single-process" if single_process else "multi-process"
            self._print(
                f"New-signal candidate search start={search_start}, "
                f"known_channels={len(self.chnl_pred_list)}, "
                f"candidate_lists={[len(bits) for bits in chnl_extended_bits_list]}, "
                f"total_combinations={int(total_combinations)}, mode={mode}"
            )
            if single_process:
                detected = self._detect_new_signal_single_process(
                    search_start,
                    state_id,
                    chnl_extended_bits_list,
                    trigger_t=abnorml_t,
                    return_candidates=(
                        Settings.RESIDUAL_DISCOVERY_MULTI_HYPOTHESIS_ENABLED
                        and len(self.chnl_pred_list)
                        >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
                    ),
                )
            else:
                detected = self._detect_new_signal_multi_process(
                    search_start,
                    state_id,
                    chnl_extended_bits_list,
                    trigger_t=abnorml_t,
                    return_candidates=(
                        Settings.RESIDUAL_DISCOVERY_MULTI_HYPOTHESIS_ENABLED
                        and len(self.chnl_pred_list)
                        >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
                    ),
                )
            if isinstance(detected, list):
                all_detection_candidates.extend(detected)
                continue
            if detected:
                return True
        if all_detection_candidates:
            self._print(
                f"Evaluating {len(all_detection_candidates)} pooled "
                "new-signal hypotheses across search starts"
            )
            return self._process_detection_candidates(
                all_detection_candidates,
                abnorml_t,
                state_id,
                trigger_t=abnorml_t,
            )
        return False

    def _new_signal_search_starts(self, abnorml_t, base_waveform):
        """Return start hypotheses around a trigger point.

        The anomaly detector tells us that *somewhere nearby* the residual
        became suspicious; it is not a reliable start-position estimator.  For
        late discovery, prioritize legal-interval preamble synchronization
        hypotheses and keep the raw anomaly trigger only as a fallback.
        """
        if not self.chnl_pred_list:
            return [abnorml_t]
        max_interval = max(item.interval for item in self.chnl_pred_list)
        prefix_bits = (
            len(self.stationary_processor.preamble)
            + len(Settings.CHECK_CODE)
        )
        lookaround = max_interval * max(1, prefix_bits)
        late_sync_enabled = (
            Settings.RESIDUAL_SYNC_START_REGION_ENABLED
            and len(self.chnl_pred_list)
            >= Settings.RESIDUAL_SYNC_START_MIN_KNOWN_CHANNELS
        )

        starts = []

        def append_start(candidate):
            candidate = int(candidate)
            if candidate < 0 or candidate >= len(self.yRx):
                return
            if all(abs(candidate - item) > max(1, max_interval // 2) for item in starts):
                starts.append(candidate)

        if late_sync_enabled:
            for entry in self._onset_search_starts(
                abnorml_t,
                base_waveform,
                max_interval,
            ):
                onset_start = int(entry["start"])
                append_start(onset_start)
                self._log(
                    f"Onset-region start candidate t={abnorml_t}: "
                    f"start={onset_start}, "
                    f"score={entry['score']:.4f}, "
                    f"components={entry.get('components', {})}"
                )

        if (
            not late_sync_enabled
            or (
                Settings.RESIDUAL_SYNC_START_INCLUDE_TRIGGER_FALLBACK
                and not starts
            )
        ):
            append_start(abnorml_t)

        window_start = max(0, int(abnorml_t) - lookaround)
        if (
            not late_sync_enabled
            and Settings.RESIDUAL_BACKWARD_SEARCH_ENABLED
            and window_start < abnorml_t
        ):
            residual = np.abs(
                self.yRx[window_start:abnorml_t]
                - base_waveform[window_start:abnorml_t]
            )
            residual_start = None
            if len(residual) >= 4:
                baseline_len = max(4, len(residual) // 3)
                baseline = residual[:baseline_len]
                median = float(np.median(baseline))
                mad = float(np.median(np.abs(baseline - median)))
                threshold = median + max(
                    4.0 * mad,
                    0.15 * float(np.max(residual)),
                )
                above = residual > threshold
                sustain = max(2, min(5, max_interval // 6))
                for index in range(0, len(above) - sustain + 1):
                    if np.all(above[index:index + sustain]):
                        residual_start = window_start + index
                        break
            if residual_start is not None:
                append_start(residual_start)

        if not late_sync_enabled and Settings.RESIDUAL_FORWARD_SEARCH_ENABLED:
            forward_start = int(abnorml_t)
            forward_end = min(len(self.yRx), forward_start + lookaround)
            skip = max(1, max_interval // 2)
            if forward_end - forward_start > skip + 3:
                residual = np.abs(
                    self.yRx[forward_start:forward_end]
                    - base_waveform[forward_start:forward_end]
                )
                search_residual = residual[skip:]
                if len(search_residual) > 0:
                    peak_idx = forward_start + skip + int(np.argmax(search_residual))
                    # Molecular pulse maxima lag the effective signal onset, so
                    # shift back by about one known-channel interval.
                    append_start(peak_idx - max_interval)

        limit = (
            int(Settings.RESIDUAL_SYNC_START_TOTAL_TOP_K)
            if late_sync_enabled
            else int(Settings.RESIDUAL_SEARCH_MAX_STARTS)
        )
        self._log(
            f"Alternate new-signal starts for t={abnorml_t}: {starts}"
        )
        return starts[:max(1, limit)]

    @staticmethod
    def _score_onset_start(onset_contrast, pre_energy, post_energy, distance):
        """Score one onset-start candidate with the trained ridge formula."""
        features = {
            "log_onset_contrast": float(np.log1p(max(onset_contrast, 0.0))),
            "log_post_energy": float(np.log1p(max(post_energy, 0.0))),
            "log_pre_energy": float(np.log1p(max(pre_energy, 0.0))),
            "distance_intervals": float(distance),
        }
        feature_names = Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURES
        weights = Settings.RESIDUAL_SYNC_START_ONSET_SCORE_WEIGHTS
        means = Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_MEAN
        stds = Settings.RESIDUAL_SYNC_START_ONSET_SCORE_FEATURE_STD
        score = float(Settings.RESIDUAL_SYNC_START_ONSET_SCORE_INTERCEPT)
        for name in feature_names:
            std = max(float(stds[name]), 1e-12)
            standardized = (features[name] - float(means[name])) / std
            score += float(weights[name]) * standardized
        return score, features

    def _onset_search_starts(self, abnorml_t, base_waveform, interval_scale):
        """Propose start positions from onset contrast only.

        This pre-extension search deliberately avoids scoring candidate
        intervals.  It scans back across the whole preamble span because the
        anomaly trigger can fire near a later preamble lobe instead of the
        effective signal onset.
        """
        interval_scale = max(1, int(interval_scale))
        trigger = int(abnorml_t)
        residual = np.asarray(self.yRx - base_waveform, dtype=float)
        positive = np.maximum(residual, 0.0)
        if len(positive) == 0:
            return []

        preamble_span = (
            max(1, len(str(self.stationary_processor.preamble)))
            if len(self.chnl_pred_list) >= 3
            else 1
        )
        scan_low = max(0, trigger - interval_scale * preamble_span)
        scan_high = min(len(positive) - 1, trigger + interval_scale)
        if scan_high < scan_low:
            return []

        eps = 1e-12
        onset_window = max(3, interval_scale // 2)
        scored = []
        for start in range(scan_low, scan_high + 1):
            pre_low = max(0, start - onset_window)
            pre_high = max(0, start)
            post_low = max(0, start)
            post_high = min(len(positive), start + onset_window)
            if post_high <= post_low:
                continue

            pre = positive[pre_low:pre_high]
            post = positive[post_low:post_high]
            pre_energy = (
                float(np.sqrt(np.mean(pre * pre)))
                if len(pre) > 0
                else 0.0
            )
            post_energy = float(np.sqrt(np.mean(post * post)))
            onset_contrast = post_energy / max(pre_energy, eps)
            distance = abs(float(start) - float(trigger)) / float(interval_scale)
            score, score_features = self._score_onset_start(
                onset_contrast,
                pre_energy,
                post_energy,
                distance,
            )
            scored.append({
                "score": float(score),
                "start": int(start),
                "components": {
                    "score_model": "trained_onset_ridge",
                    "onset_contrast": float(onset_contrast),
                    "pre_energy": float(pre_energy),
                    "post_energy": float(post_energy),
                    "distance_intervals": float(distance),
                    **score_features,
                },
            })

        scored.sort(key=lambda item: item["score"], reverse=True)
        selected = []
        min_sep = max(
            1,
            int(
                round(
                    float(interval_scale)
                    * float(Settings.RESIDUAL_SYNC_START_MIN_SEPARATION_RATIO)
                )
            ),
        )
        for item in scored:
            if all(abs(item["start"] - old["start"]) > min_sep for old in selected):
                selected.append(item)
            if len(selected) >= int(Settings.RESIDUAL_SYNC_START_TOTAL_TOP_K):
                break
        return selected

    def _transform_sync_search_starts(self, abnorml_t, base_waveform):
        """Propose starts from a legal-interval preamble synchronization map."""
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_TRANSFORM_SYNC_MIN_KNOWN_CHANNELS
        ):
            return []

        interval_args = self._new_signal_interval_spec(self.chnl_pred_list)
        intervals = []
        candidates = interval_args.get("interval_candidates")
        ranges = interval_args.get("interval_ranges")
        if candidates:
            intervals.extend(int(item) for item in candidates if item)
        if ranges:
            for low, high in ranges:
                intervals.extend(range(int(np.ceil(low)), int(np.floor(high)) + 1))
        if not intervals:
            intervals = range(
                int(Settings.CHANNEL_INTERVAL_SEARCH_MIN),
                int(Settings.CHANNEL_INTERVAL_SEARCH_MAX) + 1,
            )
        intervals = sorted({interval for interval in intervals if interval > 0})
        if not intervals:
            return []

        next_interval = max(intervals)
        key_points = []
        for item in self.chnl_pred_list:
            try:
                key_points.append(float(item.key_point1[0]))
            except Exception:
                pass
        key_point = int(round(float(np.median(key_points)))) if key_points else 0
        preamble = str(self.stationary_processor.preamble)
        one_indices = [idx for idx, bit in enumerate(preamble) if bit == "1"]
        zero_indices = [idx for idx, bit in enumerate(preamble) if bit == "0"]
        if not one_indices:
            return []

        back_intervals = self._sync_start_back_intervals(preamble)
        search_low = max(
            0,
            int(abnorml_t)
            - back_intervals * next_interval,
        )
        search_high = min(
            len(self.yRx) - 1,
            int(abnorml_t)
            + int(Settings.RESIDUAL_TRANSFORM_SEARCH_FORWARD_INTERVALS)
            * next_interval,
        )
        residual = np.asarray(self.yRx - base_waveform, dtype=float)
        positive = np.maximum(residual, 0.0)
        negative = np.maximum(-residual, 0.0)

        scored = []
        eps = 1e-12
        for interval in intervals:
            radius = max(1, min(4, int(interval) // 6))
            max_start = len(positive) - (
                key_point + (len(preamble) - 1) * int(interval) + radius + 1
            )
            high = min(search_high, max_start)
            if high < search_low:
                continue
            interval_scored = []
            for start in range(search_low, high + 1):
                one_support = []
                zero_support = []
                neg_support = []
                for bit_index in one_indices:
                    center = start + key_point + bit_index * int(interval)
                    low = max(0, center - radius)
                    hi = min(len(positive), center + radius + 1)
                    if hi <= low:
                        break
                    one_support.append(float(np.max(positive[low:hi])))
                    neg_support.append(float(np.max(negative[low:hi])))
                else:
                    for bit_index in zero_indices:
                        center = start + key_point + bit_index * int(interval)
                        low = max(0, center - radius)
                        hi = min(len(positive), center + radius + 1)
                        if hi > low:
                            zero_support.append(float(np.max(positive[low:hi])))
                    if not one_support:
                        continue
                    one = np.asarray(one_support, dtype=float)
                    zero = (
                        np.asarray(zero_support, dtype=float)
                        if zero_support
                        else np.asarray([0.0])
                    )
                    neg = (
                        np.asarray(neg_support, dtype=float)
                        if neg_support
                        else np.asarray([0.0])
                    )
                    one_mean = float(np.mean(one))
                    one_peak = float(np.max(one))
                    background = max(
                        float(np.percentile(zero, 75)) if len(zero) else 0.0,
                        eps,
                    )
                    hit_fraction = float(
                        np.mean(one > max(background, 0.25 * one_peak))
                    )
                    energy_ratio = one_mean / max(background, eps)
                    zero_ratio = float(np.mean(zero)) / max(one_mean, eps)
                    negative_ratio = float(np.mean(neg)) / max(one_mean, eps)
                    pre_low = max(0, start - int(interval))
                    pre_high = max(0, start)
                    post_low = max(0, start)
                    post_high = min(len(positive), start + int(interval))
                    pre_energy = (
                        float(np.sqrt(np.mean(positive[pre_low:pre_high] ** 2)))
                        if pre_high > pre_low else 0.0
                    )
                    post_energy = (
                        float(np.sqrt(np.mean(positive[post_low:post_high] ** 2)))
                        if post_high > post_low else 0.0
                    )
                    onset_contrast = post_energy / max(pre_energy, eps)
                    pre_leakage = pre_energy / max(one_mean, eps)
                    early = max(
                        0.0,
                        (float(abnorml_t) - float(start)) / max(float(interval), 1.0),
                    )
                    distance = (
                        abs(float(start) - float(abnorml_t))
                        / max(float(next_interval), 1.0)
                    )
                    score = (
                        np.log1p(max(energy_ratio, 0.0))
                        + hit_fraction
                        + 0.25 * np.log1p(max(onset_contrast, 0.0))
                        - 0.4 * np.log1p(max(zero_ratio, 0.0))
                        - 0.3 * np.log1p(max(negative_ratio, 0.0))
                        - 0.25 * np.log1p(max(pre_leakage, 0.0))
                        - 0.20 * early
                        - 0.03 * distance
                    )
                    interval_scored.append({
                        "score": float(score),
                        "start": int(start),
                        "interval": int(interval),
                        "components": {
                            "energy_ratio": float(energy_ratio),
                            "hit_fraction": float(hit_fraction),
                            "zero_ratio": float(zero_ratio),
                            "negative_ratio": float(negative_ratio),
                            "onset_contrast": float(onset_contrast),
                            "pre_leakage": float(pre_leakage),
                            "early_intervals": float(early),
                            "distance_intervals": float(distance),
                        },
                    })
            interval_scored.sort(key=lambda item: item["score"], reverse=True)
            interval_selected = []
            interval_sep = max(
                1,
                int(
                    round(
                        float(interval)
                        * float(Settings.RESIDUAL_SYNC_START_MIN_SEPARATION_RATIO)
                    )
                ),
            )
            for item in interval_scored:
                if all(
                    abs(item["start"] - old["start"]) > interval_sep
                    for old in interval_selected
                ):
                    interval_selected.append(item)
                    scored.append(item)
                if (
                    len(interval_selected)
                    >= int(Settings.RESIDUAL_SYNC_STARTS_PER_INTERVAL)
                ):
                    break

        scored.sort(key=lambda item: item["score"], reverse=True)
        selected = []
        min_sep = max(
            1,
            int(
                round(
                    float(next_interval)
                    * float(Settings.RESIDUAL_SYNC_START_MIN_SEPARATION_RATIO)
                )
            ),
        )
        for item in scored:
            if all(abs(item["start"] - old["start"]) > min_sep for old in selected):
                selected.append(item)
            if len(selected) >= int(Settings.RESIDUAL_SYNC_START_TOTAL_TOP_K):
                break
        return selected

    @staticmethod
    def _sync_start_back_intervals(preamble):
        """Backward sync-window size in symbol intervals.

        This is deliberately tied to the synchronization-head geometry rather
        than just a tunable look-back constant.  The anomaly detector may fire
        on a later preamble pulse or even the check-code transition, so a late
        new-signal search must include starts whose preamble began several
        symbols before the trigger.  Otherwise the correct start is not merely
        low-ranked; it is absent from the candidate set.
        """
        preamble_span = max(1, len(str(preamble)) - 1)
        configured = max(0, int(Settings.RESIDUAL_TRANSFORM_SEARCH_BACK_INTERVALS))
        early_limit = 0
        if Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS is not None:
            try:
                early_limit = int(
                    np.ceil(float(Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS))
                )
            except Exception:
                early_limit = 0
        return max(configured, preamble_span, early_limit)

    def _detect_new_signal_single_process(
        self,
        abnorml_t,
        state_id,
        chnl_extended_bits_list,
        trigger_t=None,
        return_candidates=False,
    ):
        """Evaluate new-signal candidates in the current process."""
        top_candidates = []
        retry_limit = self._candidate_acceptance_retry_limit()
        adaptive_profile = self._build_adaptive_score_profile(abnorml_t)
        all_combinations = list(product(*chnl_extended_bits_list))
        all_combinations = self._prefilter_new_signal_combinations(
            abnorml_t,
            all_combinations,
        )
        total_combinations = len(all_combinations)

        for index, combination in enumerate(all_combinations, start=1):
            result = self._evaluate_combination(
                combination,
                abnorml_t,
                adaptive_profile,
                trigger_t=trigger_t,
            )
            if result:
                self._insert_top_candidate(
                    top_candidates,
                    result,
                    retry_limit,
                )
            self._update_new_signal_progress(index, total_combinations)

        if return_candidates:
            return top_candidates

        return self._process_detection_candidates(
            top_candidates,
            abnorml_t,
            state_id,
            trigger_t=trigger_t,
        )

    def _detect_new_signal_multi_process(
        self,
        abnorml_t,
        state_id,
        chnl_extended_bits_list,
        trigger_t=None,
        return_candidates=False,
    ):
        """Evaluate new-signal candidates with multiprocessing."""
        interval_args = self._new_signal_interval_spec(
            self.chnl_pred_list
        )
        adaptive_profile = self._build_adaptive_score_profile(abnorml_t)
        shared_data = {
            'yRx': self.yRx,
            'abnorml_t': abnorml_t,
            'chnl_pred_list': self.chnl_pred_list,
            'signal_processor': self.signal_processor,
            'stationary_processor': self.stationary_processor,
            'interval_args': interval_args,
            'adaptive_profile': adaptive_profile,
            'trigger_t': trigger_t,
        }

        all_combinations = list(product(*chnl_extended_bits_list))
        all_combinations = self._prefilter_new_signal_combinations(
            abnorml_t,
            all_combinations,
        )

        chunk_size = max(1, len(all_combinations) // (Settings.PROCESSING_MULTI_PROCESSING_NUM * 4))
        chunks = [all_combinations[i:i + chunk_size]
                for i in range(0, len(all_combinations), chunk_size)]
        self._print(
            f"Evaluating {len(all_combinations)} new-signal combinations "
            f"in {len(chunks)} chunks with up to "
            f"{min(Settings.PROCESSING_MULTI_PROCESSING_NUM, mp.cpu_count())} workers"
        )

        top_candidates = []
        retry_limit = self._candidate_acceptance_retry_limit()

        worker_settings = {name: value for name, value in vars(Settings).items() if name.isupper()}
        with mp.Pool(processes=min(Settings.PROCESSING_MULTI_PROCESSING_NUM, mp.cpu_count()),
                     initializer=_configure_candidate_worker, initargs=(worker_settings,)) as pool:
            tasks = [(chunk, shared_data) for chunk in chunks]

            for index, chunk_result in enumerate(pool.imap(self._process_chunk, tasks), start=1):
                if chunk_result:
                    for result in chunk_result:
                        self._insert_top_candidate(
                            top_candidates,
                            result,
                            retry_limit,
                        )
                self._update_new_signal_progress(index, len(chunks))

        if return_candidates:
            return top_candidates

        return self._process_detection_candidates(
            top_candidates,
            abnorml_t,
            state_id,
            trigger_t=trigger_t,
        )

    def _candidate_acceptance_retry_limit(self):
        """Number of fully scored candidates to retry at acceptance time."""
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return 1
        return max(
            1,
            int(Settings.RESIDUAL_CANDIDATE_ACCEPTANCE_RETRY_TOP_K),
        )

    @staticmethod
    def _insert_top_candidate(candidates, result, limit):
        """Keep candidates sorted by score, truncated to ``limit`` entries."""
        signature = DynamicDecoder._candidate_signature(result)
        if signature is not None:
            for index, existing in enumerate(candidates):
                if DynamicDecoder._candidate_signature(existing) == signature:
                    if result[0] < existing[0]:
                        candidates[index] = result
                        candidates.sort(key=lambda item: item[0])
                    return
        candidates.append(result)
        candidates.sort(key=lambda item: item[0])
        if len(candidates) > limit:
            del candidates[limit:]

    @staticmethod
    def _candidate_signature(result):
        """Return a coarse signature used to diversify retry candidates."""
        try:
            _score, _mse, chnl_info, _combination, quality = result
            start = quality.get("start_pos", None)
            if start is None:
                return None
            return (
                int(round(float(start))),
                int(round(float(chnl_info.interval))),
            )
        except Exception:
            return None

    @staticmethod
    def _new_signal_interval_spec(chnl_pred_list):
        """Return interval-estimation kwargs for the next signal."""
        channel_index = len(chnl_pred_list) + 1
        return Settings.get_interval_estimator_args(channel_index)

    def _prefilter_new_signal_combinations(self, abnorml_t, combinations):
        """Keep only cheap residual-fit winners before full channel fitting."""
        combinations = list(combinations)
        if (
            not Settings.RESIDUAL_CANDIDATE_PREFILTER_ENABLED
            or len(combinations)
            <= Settings.RESIDUAL_CANDIDATE_PREFILTER_MIN_COMBINATIONS
        ):
            return combinations

        top_k = max(1, int(Settings.RESIDUAL_CANDIDATE_PREFILTER_TOP_K))
        if len(combinations) <= top_k:
            return combinations

        max_interval = max(item.interval for item in self.chnl_pred_list)
        prefix_bits = (
            len(self.stationary_processor.preamble)
            + len(Settings.CHECK_CODE)
            + 2
        )
        start = max(0, int(abnorml_t))
        end = min(len(self.yRx), start + prefix_bits * max_interval)
        if end <= start:
            return combinations[:top_k]

        scored = []
        interval_valid_count = 0
        learned_mode = (
            getattr(
                Settings,
                "RESIDUAL_CANDIDATE_PREFILTER_RANKER_MODE",
                "baseline",
            )
            == "learned"
        )
        candidate_rank_maps = (
            self._prefilter_candidate_rank_maps(combinations)
            if learned_mode
            else None
        )
        if learned_mode:
            feature_rows = self._learned_prefilter_feature_rows(
                combinations,
                start,
                end,
                max_interval,
                candidate_rank_maps,
            )
            scores = self._learned_prefilter_scores(feature_rows)
            for combination, score in zip(combinations, scores):
                scored.append(((float(score),), combination))
        else:
            for combination in combinations:
                background = self._candidate_background(combination)
                residual = self.yRx[start:end] - background[start:end]
                # Correct known-channel extensions should leave a cleaner
                # residual window; wrong extensions add extra unexplained
                # known-channel energy before and around the emerging preamble.
                energy = float(np.mean(residual * residual))
                roughness = (
                    float(np.mean(np.diff(residual) ** 2))
                    if len(residual) > 1
                    else 0.0
                )
                energy_roughness_score = energy + 0.1 * roughness
                interval_key = self._prefilter_interval_match_key(residual)
                if interval_key[0] == 0:
                    interval_valid_count += 1
                scored.append((
                    (interval_key, energy_roughness_score),
                    combination,
                ))

        scored.sort(key=lambda item: item[0])
        selected = [combination for _, combination in scored[:top_k]]
        mode = "learned" if learned_mode else "baseline"
        self._print(
            f"Prefiltered new-signal combinations {len(combinations)} -> "
            f"{len(selected)} over residual window [{start}, {end}); "
            f"mode={mode}, interval_valid={interval_valid_count}"
        )
        return selected

    @staticmethod
    def _prefilter_percentile_costs(values):
        """Return per-event ascending percentile costs used by the ranker."""
        n = len(values)
        if n <= 1:
            return [0.0] * n
        order = sorted(range(n), key=lambda idx: (float(values[idx]), idx))
        ranks = [0.0] * n
        denom = float(n - 1)
        for rank, idx in enumerate(order):
            ranks[idx] = rank / denom
        return ranks

    @staticmethod
    def _safe_prefilter_corr(left, right):
        """Return a finite Pearson correlation for cheap prefilter features."""
        left = np.asarray(left, dtype=float)
        right = np.asarray(right, dtype=float)
        n = min(len(left), len(right))
        if n <= 1:
            return 0.0
        left = left[:n]
        right = right[:n]
        left_std = float(np.std(left))
        right_std = float(np.std(right))
        if left_std <= 1e-12 or right_std <= 1e-12:
            return 0.0
        corr = float(np.corrcoef(left, right)[0, 1])
        return corr if np.isfinite(corr) else 0.0

    @staticmethod
    def _prefilter_candidate_rank_maps(combinations):
        """Infer per-channel candidate order from product-generated tuples."""
        maps = []
        if not combinations:
            return maps
        for channel_pos in range(len(combinations[0])):
            seen = {}
            for combination in combinations:
                bits = combination[channel_pos]
                if bits not in seen:
                    seen[bits] = len(seen)
            maps.append(seen)
        return maps

    def _learned_prefilter_feature_rows(
        self,
        combinations,
        start,
        end,
        max_interval,
        candidate_rank_maps,
    ):
        """Compute online features matching the training CSV definition."""
        guard = int(max_interval) * 2
        feature_start = max(0, start - guard)
        feature_end = end
        if feature_end <= feature_start:
            return []

        y_segment = np.asarray(self.yRx[feature_start:feature_end], dtype=float)
        pre_len = max(0, start - feature_start)
        post_offset = pre_len
        rows = []

        for combination in combinations:
            background = self._candidate_background(combination)
            residual = y_segment - background[feature_start:feature_end]
            post_residual = residual[post_offset:]
            pre_residual = residual[:pre_len]

            energy = (
                float(np.mean(post_residual * post_residual))
                if len(post_residual)
                else 0.0
            )
            roughness = (
                float(np.mean(np.diff(post_residual) ** 2))
                if len(post_residual) > 1
                else 0.0
            )
            pre_energy = (
                float(np.mean(pre_residual * pre_residual))
                if len(pre_residual)
                else 0.0
            )

            abs_corrs = []
            neg_corrs = []
            candidate_rank_sum = 0
            for channel_pos, bits in enumerate(combination):
                if channel_pos >= len(self.chnl_pred_list):
                    break
                if candidate_rank_maps and channel_pos < len(candidate_rank_maps):
                    candidate_rank_sum += candidate_rank_maps[channel_pos].get(
                        bits,
                        0,
                    )
                wave = self.chnl_pred_list[channel_pos].generate_waveform_from_bits(
                    bits
                )
                corr = self._safe_prefilter_corr(
                    residual,
                    wave[feature_start:feature_end],
                )
                abs_corrs.append(abs(corr))
                neg_corrs.append(max(0.0, -corr))

            rows.append({
                "energy_roughness_score": energy + 0.1 * roughness,
                "pre_residual_energy": pre_energy,
                "mean_abs_known_corr": float(np.mean(abs_corrs))
                if abs_corrs
                else 0.0,
                "max_abs_known_corr": float(np.max(abs_corrs))
                if abs_corrs
                else 0.0,
                "mean_negative_known_corr": float(np.mean(neg_corrs))
                if neg_corrs
                else 0.0,
                "max_negative_known_corr": float(np.max(neg_corrs))
                if neg_corrs
                else 0.0,
                "candidate_rank_sum": float(candidate_rank_sum),
            })

        return rows

    def _learned_prefilter_scores(self, feature_rows):
        """Apply pairwise-logistic weights after per-event rank normalization."""
        if not feature_rows:
            return []
        weights = getattr(
            Settings,
            "RESIDUAL_CANDIDATE_PREFILTER_LEARNED_WEIGHTS",
            {},
        )
        normalized = {}
        for feature in weights:
            normalized[feature] = self._prefilter_percentile_costs([
                row.get(feature, 0.0)
                for row in feature_rows
            ])

        scores = []
        for idx in range(len(feature_rows)):
            score = 0.0
            for feature, weight in weights.items():
                try:
                    score += float(weight) * float(normalized[feature][idx])
                except Exception:
                    continue
            scores.append(score)
        return scores

    def _prefilter_interval_match_key(self, residual):
        """Cheaply score whether a residual can match legal next intervals."""
        if not Settings.RESIDUAL_CANDIDATE_PREFILTER_INTERVAL_ENABLED:
            return (0, 0.0)

        interval_args = self._new_signal_interval_spec(self.chnl_pred_list)
        if (
            interval_args.get("interval_ranges") is None
            and interval_args.get("interval_candidates") is None
        ):
            return (0, 0.0)

        positive = np.maximum(np.asarray(residual, dtype=float), 0.0)
        if len(positive) == 0:
            return (1, float("inf"))
        peak_max = float(np.max(positive))
        if peak_max <= 0:
            return (1, float("inf"))

        try:
            from scipy.signal import find_peaks

            nonzero = positive[positive > 0]
            if len(nonzero) > 0:
                median = float(np.median(nonzero))
                mad = float(np.median(np.abs(nonzero - median)))
            else:
                median = 0.0
                mad = 0.0
            height = max(0.15 * peak_max, median + 2.0 * mad)
            peaks, _ = find_peaks(positive, height=height)
        except Exception:
            peaks = np.array([], dtype=int)

        required = (
            min(
                self.stationary_processor.n_peak,
                max(2, int(Settings.PREAMBLE_PARTIAL_MATCH_MIN_PEAKS)),
            )
            if Settings.PREAMBLE_PARTIAL_MATCH_ENABLED
            else self.stationary_processor.n_peak
        )
        if len(peaks) < required:
            return (1, float("inf"))

        _, _, err = self.stationary_processor.non_continuous_matching(
            peaks.tolist(),
            self.stationary_processor.n_peak,
            self.stationary_processor.preamble_peak_offsets,
            **interval_args,
        )
        if err == float("inf"):
            return (1, float("inf"))
        return (0, float(err) / max(np.sqrt(required), 1.0))

    def _process_chunk(self, args):
        """Evaluate one chunk of candidate combinations in a worker task."""
        chunk, shared_data = args
        retry_limit = (
            max(
                1,
                int(Settings.RESIDUAL_CANDIDATE_ACCEPTANCE_RETRY_TOP_K),
            )
            if len(shared_data["chnl_pred_list"])
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
            else 1
        )
        chunk_candidates = []

        for combination in chunk:
            result = self._evaluate_combination_worker(combination, shared_data)
            if result:
                self._insert_top_candidate(
                    chunk_candidates,
                    result,
                    retry_limit,
                )

        return chunk_candidates or None

    @staticmethod
    def _onset_peak1_x_from_channels(chnl_pred_list):
        """Estimate pulse peak delay relative to an onset from known channels."""
        key_points = []
        for channel in chnl_pred_list:
            try:
                key_points.append(float(channel.key_point1[0]))
            except Exception:
                continue
        if not key_points:
            return None
        return int(round(float(np.median(key_points))))

    def _evaluate_combination(
        self,
        combination,
        abnorml_t,
        adaptive_profile=None,
        trigger_t=None,
    ):
        """Score one channel-extension combination on the residual waveform."""
        try:
            _chnl_bits_waveform = np.zeros_like(self.yRx, dtype=np.float64)

            for i in range(len(combination)):
                _tmp_chnl = self.chnl_pred_list[i]
                _tmp_bits_list = combination[i]
                _chnl_bits_waveform += _tmp_chnl.generate_waveform_from_bits(_tmp_bits_list)

            _signal_diff = self.yRx[abnorml_t:] - _chnl_bits_waveform[abnorml_t:]
            _signal_diff_filtered = self.signal_processor.kalman_filter(_signal_diff)
            _signal_diff_filtered = self.signal_processor.adaptive_threshold_filter(_signal_diff_filtered)
            _signal_diff_filtered = self.signal_processor.retain_peak_points_filter(
                peak_points_num=self.stationary_processor.n_peak + Settings.PEAK_POINT_EXCE_CUT,
                yrx_data=_signal_diff_filtered
            )

            interval_args = self._new_signal_interval_spec(
                self.chnl_pred_list
            )
            channel_index = len(self.chnl_pred_list) + 1
            tmp_chnl_info, tmp_mse = self.stationary_processor.estimate_channel(
                _signal_diff,
                _signal_diff_filtered,
                interval_dev=0,
                start_pos_dev=0,
                channel_index=channel_index,
                onset_peak1_x=self._onset_peak1_x_from_channels(
                    self.chnl_pred_list
                ),
                **interval_args,
            )

            if tmp_mse < float('inf'):
                start_pos = abnorml_t + tmp_chnl_info.start_pos
                quality = self._fit_and_score_candidate_prefix(
                    tmp_chnl_info,
                    start_pos,
                    _chnl_bits_waveform,
                    adaptive_profile,
                )
                quality["_interval_ranker_candidates"] = list(
                    getattr(
                        tmp_chnl_info,
                        "extrema_pairwise_candidates",
                        [],
                    )
                )
                quality["search_start"] = int(abnorml_t)
                quality["trigger_t"] = (
                    int(trigger_t) if trigger_t is not None else int(abnorml_t)
                )
                if (
                    len(self.chnl_pred_list)
                    >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
                ):
                    score = self._candidate_quality_key(
                        quality,
                        known_channel_count=len(self.chnl_pred_list),
                        channel_mse=tmp_mse,
                    )
                else:
                    score = (tmp_mse, quality["prefix_mse"])
                return (
                    score,
                    tmp_mse,
                    tmp_chnl_info,
                    combination,
                    quality,
                )

        except Exception as e:
            self._log(f"Combination evaluation failed: {e}", level="WARNING")

        return None

    def _evaluate_combination_worker(self, combination, shared_data):
        """Worker-safe variant of combination evaluation for multiprocessing."""
        try:
            yRx = shared_data['yRx']
            abnorml_t = shared_data['abnorml_t']
            chnl_pred_list = shared_data['chnl_pred_list']
            signal_processor = shared_data['signal_processor']
            stationary_processor = shared_data['stationary_processor']
            interval_args = shared_data.get('interval_args', {})
            adaptive_profile = shared_data.get('adaptive_profile')
            trigger_t = shared_data.get('trigger_t')
            channel_index = len(chnl_pred_list) + 1
            onset_peak1_x = DynamicDecoder._onset_peak1_x_from_channels(
                chnl_pred_list
            )

            _chnl_bits_waveform = np.zeros_like(yRx, dtype=np.float64)

            for i in range(len(combination)):
                _tmp_chnl = chnl_pred_list[i]
                _tmp_bits_list = combination[i]
                _chnl_bits_waveform += _tmp_chnl.generate_waveform_from_bits(_tmp_bits_list)

            _signal_diff = yRx[abnorml_t:] - _chnl_bits_waveform[abnorml_t:]
            _signal_diff_filtered = signal_processor.kalman_filter(_signal_diff)
            _signal_diff_filtered = signal_processor.adaptive_threshold_filter(_signal_diff_filtered)
            _signal_diff_filtered = signal_processor.retain_peak_points_filter(
                peak_points_num=stationary_processor.n_peak + Settings.PEAK_POINT_EXCE_CUT,
                yrx_data=_signal_diff_filtered
            )

            tmp_chnl_info, tmp_mse = stationary_processor.estimate_channel(
                _signal_diff,
                _signal_diff_filtered,
                interval_dev=0,
                start_pos_dev=0,
                channel_index=channel_index,
                onset_peak1_x=onset_peak1_x,
                **interval_args,
            )

            if tmp_mse < float('inf'):
                start_pos = abnorml_t + tmp_chnl_info.start_pos
                quality = DynamicDecoder._fit_and_score_candidate_prefix_static(
                    yRx,
                    tmp_chnl_info,
                    start_pos,
                    _chnl_bits_waveform,
                    adaptive_profile,
                )
                quality["_interval_ranker_candidates"] = list(
                    getattr(
                        tmp_chnl_info,
                        "extrema_pairwise_candidates",
                        [],
                    )
                )
                quality["search_start"] = int(abnorml_t)
                quality["trigger_t"] = (
                    int(trigger_t) if trigger_t is not None else int(abnorml_t)
                )
                if (
                    len(chnl_pred_list)
                    >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
                ):
                    score = DynamicDecoder._candidate_quality_key_static(
                        quality,
                        known_channel_count=len(chnl_pred_list),
                        channel_mse=tmp_mse,
                    )
                else:
                    score = (tmp_mse, quality["prefix_mse"])
                return (
                    score,
                    tmp_mse,
                    tmp_chnl_info,
                    combination,
                    quality,
                )

        except Exception as e:
            pass

        return None

    def _process_detection_candidates(
        self,
        candidates,
        abnorml_t,
        state_id,
        trigger_t=None,
    ):
        """Try fully scored candidates in rank order until one is accepted."""
        self._dump_interval_ranker_training_rows(
            candidates,
            abnorml_t,
            trigger_t=trigger_t,
        )
        candidates = self._apply_interval_support_to_candidates(candidates)
        candidates = self._strip_interval_ranker_candidate_payload(candidates)
        candidates = sorted(candidates or [], key=lambda item: item[0])
        if not candidates:
            return self._process_detection_result(
                float("inf"),
                None,
                None,
                None,
                abnorml_t,
                state_id,
                trigger_t=trigger_t,
            )

        if len(candidates) > 1:
            self._print(
                f"Trying {len(candidates)} ranked new-signal candidates "
                "through acceptance gate"
            )
            self._print_ranked_candidate_summary(candidates)

        for rank, (
            _score,
            best_mse,
            best_chnl,
            best_combination,
            best_quality,
        ) in enumerate(candidates, start=1):
            if len(candidates) > 1:
                self._print(
                    f"Acceptance candidate {rank}/{len(candidates)}: "
                    f"interval={best_chnl.interval}, mse={best_mse:.6f}, "
                    f"quality={best_quality}"
                )
            if self._process_detection_result(
                best_mse,
                best_chnl,
                best_combination,
                best_quality,
                abnorml_t,
                state_id,
                trigger_t=trigger_t,
            ):
                return True
        return False

    @staticmethod
    def _interval_ranker_dump_fieldnames():
        return [
            "seed",
            "event_id",
            "search_start",
            "trigger_t",
            "extend_rank",
            "extend_count",
            "true_interval",
            "interval",
            "is_true_interval",
            "candidate_score",
            "start_local",
            "start_global",
            "raw_start",
            "err",
            "hit_count",
            "matched_peak_count",
            "missing_matched_count",
            "one_support",
            "zero_support",
            "late_penalty",
            "start_votes",
            "interval_votes",
            "interval_vote_err",
            "peak_count",
            "window_start",
            "window_end",
            "residual_energy",
            "residual_roughness",
        ]

    def _dump_interval_ranker_training_rows(
        self,
        candidates,
        abnorml_t,
        trigger_t=None,
    ):
        """Persist interval-ranker rows sampled from real decoded residuals."""
        if not candidates:
            return
        dump_enabled = getattr(
            Settings,
            "INTERVAL_RANKER_TRAINING_DUMP_ENABLED",
            False,
        )
        if not dump_enabled:
            return

        channel_index = len(self.chnl_pred_list) + 1
        true_intervals = getattr(
            Settings,
            "INTERVAL_RANKER_TRAINING_TRUE_INTERVALS",
            {},
        )
        true_interval = int(true_intervals.get(channel_index, 0) or 0)
        if true_interval <= 0:
            return

        rows = []
        run_id = str(getattr(Settings, "INTERVAL_RANKER_TRAINING_RUN_ID", ""))
        trigger = int(trigger_t) if trigger_t is not None else int(abnorml_t)
        for extend_rank, (_score, _mse, chnl, _combination, quality) in enumerate(
            candidates,
            start=1,
        ):
            if not isinstance(quality, dict):
                continue
            interval_candidates = quality.get("_interval_ranker_candidates", [])
            if not interval_candidates:
                continue
            search_start = int(quality.get("search_start", abnorml_t))
            event_id = f"{run_id}:{channel_index}:{trigger}:{search_start}"
            start_global = int(
                quality.get(
                    "start_pos",
                    getattr(chnl, "start_pos", search_start),
                )
            )
            for interval_candidate in interval_candidates:
                interval = int(
                    round(float(interval_candidate.get("interval", 0)))
                )
                if interval <= 0:
                    continue
                features = dict(interval_candidate.get("features", {}) or {})
                candidate_start_local = float(
                    interval_candidate.get("d", start_global - search_start)
                )
                rows.append(
                    {
                        "seed": run_id,
                        "event_id": event_id,
                        "search_start": search_start,
                        "trigger_t": trigger,
                        "extend_rank": extend_rank,
                        "extend_count": len(candidates),
                        "true_interval": true_interval,
                        "interval": interval,
                        "is_true_interval": int(interval == true_interval),
                        "candidate_score": float(
                            interval_candidate.get(
                                "learned_score",
                                float("-inf"),
                            )
                        ),
                        "start_local": candidate_start_local,
                        "start_global": float(search_start)
                        + candidate_start_local,
                        "raw_start": candidate_start_local,
                        "err": float(interval_candidate.get("err", 0.0)),
                        "hit_count": float(features.get("hit_count", 0.0)),
                        "matched_peak_count": float(
                            features.get("matched_peak_count", 0.0)
                        ),
                        "missing_matched_count": float(
                            features.get("missing_matched_count", 0.0)
                        ),
                        "one_support": float(features.get("one_support", 0.0)),
                        "zero_support": float(features.get("zero_support", 0.0)),
                        "late_penalty": float(features.get("late_penalty", 0.0)),
                        "start_votes": float(features.get("start_votes", 0.0)),
                        "interval_votes": float(
                            np.expm1(
                                float(features.get("log_interval_votes", 0.0))
                            )
                        ),
                        "interval_vote_err": float(
                            features.get("interval_vote_err", 0.0)
                        ),
                        "peak_count": 0,
                        "window_start": search_start,
                        "window_end": "",
                        "residual_energy": "",
                        "residual_roughness": "",
                    }
                )

        if not rows:
            return
        path = Path(Settings.INTERVAL_RANKER_TRAINING_DUMP_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=self._interval_ranker_dump_fieldnames(),
            )
            if write_header:
                writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def _interval_ranker_float(value, default=0.0):
        try:
            out = float(value)
            return out if np.isfinite(out) else default
        except Exception:
            return default

    @staticmethod
    def _interval_ranker_mean(values):
        values = list(values)
        return float(np.mean(values)) if values else 0.0

    @staticmethod
    def _interval_ranker_top_mean(values, k):
        values = sorted(
            (float(value) for value in values if np.isfinite(float(value))),
            reverse=True,
        )
        if not values:
            return 0.0
        return float(np.mean(values[: max(1, int(k))]))

    @classmethod
    def _interval_ranker_compact_features(cls, rows):
        if not rows:
            return {}
        scores = [
            cls._interval_ranker_float(row.get("candidate_score"))
            for row in rows
        ]
        sorted_scores = sorted(scores, reverse=True)
        second_score = (
            sorted_scores[1] if len(sorted_scores) > 1 else sorted_scores[0]
        )
        extend_ranks = [
            cls._interval_ranker_float(row.get("extend_rank"), 1.0)
            for row in rows
        ]
        extend_count = max(
            cls._interval_ranker_float(row.get("extend_count"), 1.0)
            for row in rows
        )
        extend_percentiles = [
            (rank - 1.0) / max(extend_count - 1.0, 1.0)
            for rank in extend_ranks
        ]
        return {
            "support_count": float(len(rows)),
            "unique_extend_count": float(
                len({int(round(row.get("extend_rank", 0))) for row in rows})
            ),
            "top4_mean": cls._interval_ranker_top_mean(scores, 4),
            "second_score": float(second_score),
            "score_gap": float(sorted_scores[0] - second_score),
            "max_hit_count": max(
                cls._interval_ranker_float(row.get("hit_count"))
                for row in rows
            ),
            "mean_hit_count": cls._interval_ranker_mean(
                cls._interval_ranker_float(row.get("hit_count"))
                for row in rows
            ),
            "max_matched_peak_count": max(
                cls._interval_ranker_float(row.get("matched_peak_count"))
                for row in rows
            ),
            "min_err": min(
                cls._interval_ranker_float(row.get("err")) for row in rows
            ),
            "mean_interval_vote_err": cls._interval_ranker_mean(
                cls._interval_ranker_float(row.get("interval_vote_err"))
                for row in rows
            ),
            "best_extend_percentile": min(extend_percentiles),
        }

    @classmethod
    def _interval_ranker_score(cls, features):
        if getattr(Settings, "RESIDUAL_INTERVAL_RANKER_MODE", "") != "compact_ridge":
            return None
        weights = getattr(Settings, "RESIDUAL_INTERVAL_RANKER_WEIGHTS", {})
        score = float(getattr(Settings, "RESIDUAL_INTERVAL_RANKER_INTERCEPT", 0.0))
        for name in getattr(Settings, "RESIDUAL_INTERVAL_RANKER_FEATURES", []):
            score += float(weights.get(name, 0.0)) * float(features.get(name, 0.0))
        return float(score)

    @classmethod
    def _interval_ranker_rows_by_interval(cls, candidates):
        by_interval = {}
        extend_count = max(1, len(candidates or []))
        for extend_rank, (_score, _mse, chnl, _combination, quality) in enumerate(
            candidates or [],
            start=1,
        ):
            if not isinstance(quality, dict):
                continue
            interval_candidates = quality.get("_interval_ranker_candidates", [])
            if not interval_candidates:
                continue
            for interval_candidate in interval_candidates:
                interval = int(
                    round(float(interval_candidate.get("interval", 0) or 0))
                )
                if interval <= 0:
                    continue
                features = dict(interval_candidate.get("features", {}) or {})
                by_interval.setdefault(interval, []).append(
                    {
                        "extend_rank": float(extend_rank),
                        "extend_count": float(extend_count),
                        "candidate_score": cls._interval_ranker_float(
                            interval_candidate.get("learned_score"),
                            float("-inf"),
                        ),
                        "err": cls._interval_ranker_float(
                            interval_candidate.get("err")
                        ),
                        "hit_count": cls._interval_ranker_float(
                            features.get("hit_count")
                        ),
                        "matched_peak_count": cls._interval_ranker_float(
                            features.get("matched_peak_count")
                        ),
                        "interval_vote_err": cls._interval_ranker_float(
                            features.get("interval_vote_err")
                        ),
                    }
                )
        return by_interval

    @staticmethod
    def _strip_interval_ranker_candidate_payload(candidates):
        stripped = []
        for score, mse, chnl, combination, quality in candidates or []:
            if isinstance(quality, dict) and "_interval_ranker_candidates" in quality:
                quality = dict(quality)
                quality.pop("_interval_ranker_candidates", None)
            stripped.append((score, mse, chnl, combination, quality))
        return stripped

    def _apply_interval_support_to_candidates(self, candidates):
        """Blend interval-level pooled evidence into candidate ranking."""
        if (
            not candidates
            or not Settings.RESIDUAL_INTERVAL_SUPPORT_AGGREGATION_ENABLED
            or len(self.chnl_pred_list) < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return candidates

        ranker_rows_by_interval = self._interval_ranker_rows_by_interval(candidates)
        by_interval = {}
        for _score, _mse, chnl, _combination, quality in candidates:
            interval = int(round(float(getattr(chnl, "interval", 0))))
            interval_score = float(
                quality.get("interval_filter_score", float("-inf"))
            )
            if not np.isfinite(interval_score):
                continue
            by_interval.setdefault(interval, []).append(interval_score)
        if not by_interval and not ranker_rows_by_interval:
            return candidates

        top_k = max(1, int(Settings.RESIDUAL_INTERVAL_SUPPORT_TOP_K))
        support_by_interval = {}
        ranker_feature_by_interval = {}
        ranker_mode = getattr(Settings, "RESIDUAL_INTERVAL_RANKER_MODE", "")
        if ranker_mode == "compact_ridge" and ranker_rows_by_interval:
            for interval, rows in ranker_rows_by_interval.items():
                features = self._interval_ranker_compact_features(rows)
                ranker_score = self._interval_ranker_score(features)
                if ranker_score is None or not np.isfinite(ranker_score):
                    continue
                support_by_interval[interval] = float(ranker_score)
                ranker_feature_by_interval[interval] = features
        if not support_by_interval:
            for interval, scores in by_interval.items():
                top_scores = sorted(scores, reverse=True)[:top_k]
                max_score = max(top_scores)
                # log-sum-exp preserves continuous interval evidence without
                # letting a large candidate count overwhelm candidate quality.
                support = max_score + float(
                    np.log(np.sum(np.exp(np.asarray(top_scores) - max_score)))
                )
                support_by_interval[interval] = support
        if not support_by_interval:
            return candidates
        selected_top_k = max(
            1,
            int(getattr(Settings, "RESIDUAL_INTERVAL_SUPPORT_SELECTED_TOP_K", 1)),
        )
        selected_intervals = {
            interval
            for interval, _support in sorted(
                support_by_interval.items(),
                key=lambda item: (-item[1], item[0]),
            )[:selected_top_k]
        }

        reranked = []
        for _score, mse, chnl, combination, quality in candidates:
            interval = int(round(float(getattr(chnl, "interval", 0))))
            quality = dict(quality)
            quality["interval_filter_group_score"] = float(
                support_by_interval.get(
                    interval,
                    quality.get("interval_filter_score", float("-inf")),
                )
            )
            interval_group = ranker_rows_by_interval.get(
                interval,
                by_interval.get(interval, []),
            )
            quality["interval_filter_group_size"] = int(
                len(interval_group)
            )
            quality["interval_filter_group_selected"] = (
                interval in selected_intervals
            )
            quality["interval_ranker_mode"] = str(ranker_mode or "support")
            if interval in ranker_feature_by_interval:
                quality["interval_ranker_features"] = dict(
                    ranker_feature_by_interval[interval]
                )
            base_score = self._candidate_quality_key(
                quality,
                channel_mse=mse,
            )
            score = (
                interval not in selected_intervals,
                base_score,
            )
            reranked.append((score, mse, chnl, combination, quality))
        return reranked

    def _print_ranked_candidate_summary(self, candidates, limit=32):
        """Print compact ranking diagnostics before acceptance gates run."""
        rows = []
        for rank, (score, mse, chnl, _combination, quality) in enumerate(
            candidates[: max(1, int(limit))],
            start=1,
        ):
            vote = self._candidate_vote_score_static(quality)
            rows.append(
                {
                    "rank": rank,
                    "sort_key": score,
                    "interval": int(getattr(chnl, "interval", 0)),
                    "mse": float(mse),
                    "search_start": int(quality.get("search_start", -1)),
                    "start_pos": int(quality.get("start_pos", -1)),
                    "filter_rank": int(
                        quality.get("interval_filter_rank", 10 ** 9)
                    ),
                    "filter_score": float(
                        quality.get("interval_filter_score", float("-inf"))
                    ),
                    "filter_best_interval": int(
                        quality.get("interval_filter_best_interval", 0)
                    ),
                    "filter_best_score": float(
                        quality.get("interval_filter_best_score", float("-inf"))
                    ),
                    "filter_group_score": float(
                        quality.get("interval_filter_group_score", float("-inf"))
                    ),
                    "filter_group_size": int(
                        quality.get("interval_filter_group_size", 0)
                    ),
                    "filter_group_selected": bool(
                        quality.get("interval_filter_group_selected", False)
                    ),
                    "vote_total": float(vote.get("total", 0.0)),
                    "vote_structural": float(vote.get("structural", 0.0)),
                    "vote_ctpt": float(vote.get("ctpt", 0.0)),
                    "vote_causal": float(vote.get("causal", 0.0)),
                    "prefix_mse": float(quality.get("prefix_mse", float("inf"))),
                    "improvement": float(
                        quality.get("improvement_ratio", float("-inf"))
                    ),
                    "hit_fraction": float(
                        quality.get("preamble_hit_fraction", 0.0)
                    ),
                    "energy_ratio": float(
                        quality.get("preamble_energy_ratio", 0.0)
                    ),
                    "ctpt_score": float(quality.get("ctpt_score", 0.0)),
                    "onset_contrast": float(
                        quality.get("onset_contrast", 0.0)
                    ),
                }
            )
        self._print(f"Ranked candidate summary: {rows}")

    def _process_detection_result(
        self,
        best_mse,
        best_chnl,
        best_combination,
        best_quality,
        abnorml_t,
        state_id,
        trigger_t=None,
    ):
        """Commit the best newly detected channel to the decoder state."""
        self._clear_status()
        if best_mse == float('inf') or best_chnl is None or best_combination is None:
            self._log(f"No valid new channel detected at t={abnorml_t}", level="WARNING")
            self._print(
                f"No valid new channel detected at t={abnorml_t}; "
                f"best_mse={best_mse}, best_channel={best_chnl}"
            )
            self._print("New signal detection failed")
            return False

        search_start = (
            int(best_quality.get("search_start", abnorml_t))
            if best_quality is not None
            else int(abnorml_t)
        )
        trigger_t = (
            int(trigger_t)
            if trigger_t is not None
            else int(
                best_quality.get("trigger_t", abnorml_t)
                if best_quality is not None
                else abnorml_t
            )
        )
        start_pos = (
            int(best_quality.get("start_pos"))
            if best_quality is not None and "start_pos" in best_quality
            else search_start + best_chnl.start_pos
        )
        coarse_start_pos = start_pos
        adaptive_profile = self._build_adaptive_score_profile(search_start)
        self._print(
            f"Best new-signal candidate before acceptance: "
            f"trigger={trigger_t}, search_start={search_start}, "
            f"raw_start={start_pos}, "
            f"interval={best_chnl.interval}, mse={best_mse:.6f}, "
            f"quality={best_quality}"
        )
        if Settings.RESIDUAL_CANDIDATE_START_REFINEMENT_ENABLED:
            refinement_min_start = search_start
            if (
                Settings.RESIDUAL_SYNC_START_REGION_ENABLED
                and len(self.chnl_pred_list)
                >= Settings.RESIDUAL_SYNC_START_MIN_KNOWN_CHANNELS
            ):
                back_intervals = self._sync_start_back_intervals(
                    self.stationary_processor.preamble
                )
                refinement_min_start = max(
                    0,
                    int(trigger_t)
                    - back_intervals * max(1, int(best_chnl.interval)),
                )
            start_pos, best_quality = self._refine_candidate_start(
                best_chnl,
                best_combination,
                start_pos,
                adaptive_profile,
                min_start=refinement_min_start,
                trigger_t=trigger_t,
            )
            best_quality["search_start"] = search_start
            best_quality["trigger_t"] = trigger_t
            self._print(
                f"Best new-signal candidate after refinement: "
                f"start={start_pos}, interval={best_chnl.interval}, "
                f"quality={best_quality}"
            )
            if (
                Settings.RESIDUAL_REESTIMATE_AFTER_REFINEMENT_ENABLED
                and len(self.chnl_pred_list)
                >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
                and abs(start_pos - coarse_start_pos)
                >= max(1, best_chnl.interval // 2)
            ):
                reestimated = self._reestimate_candidate_after_refinement(
                    best_combination,
                    start_pos,
                    best_chnl.interval,
                    adaptive_profile,
                )
                if reestimated is not None:
                    (
                        refined_chnl,
                        refined_mse,
                        refined_start,
                        refined_quality,
                    ) = reestimated
                    self._print(
                        f"Re-estimated refined candidate: "
                        f"start={refined_start}, interval={refined_chnl.interval}, "
                        f"mse={refined_mse:.6f}, quality={refined_quality}"
                    )
                    old_key = (
                        self._candidate_quality_key(best_quality)
                    )
                    refined_quality["search_start"] = search_start
                    refined_quality["trigger_t"] = trigger_t
                    new_key = self._candidate_quality_key(refined_quality)
                    if new_key < old_key:
                        best_chnl = refined_chnl
                        best_mse = refined_mse
                        start_pos = refined_start
                        best_quality = refined_quality
                        self._print(
                            "Accepted re-estimated refined candidate "
                            "for new-signal scoring"
                        )
        self._save_candidate_diagnostic_plot(
            best_chnl,
            best_combination,
            start_pos,
            trigger_t,
            best_quality,
        )
        best_quality = self._augment_candidate_discovery_quality(
            best_quality,
            best_chnl,
            best_combination,
            start_pos,
            trigger_t,
        )
        min_improvement_ratio = Settings.RESIDUAL_CANDIDATE_MIN_IMPROVEMENT_RATIO
        if (
            len(self.chnl_pred_list)
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            min_improvement_ratio = (
                Settings.RESIDUAL_LATE_CANDIDATE_MIN_IMPROVEMENT_RATIO
            )

        if (
            Settings.RESIDUAL_NEW_SIGNAL_DETECTION_ENABLED
            and not self._candidate_passes_new_signal_acceptance(
                best_quality,
                min_improvement_ratio,
            )
        ):
            self._log(
                f"Rejected new signal candidate: quality={best_quality}",
                level="WARNING",
            )
            self._print(f"Rejected new signal candidate: quality={best_quality}")
            return False

        if logger.FILES_SAVE_ENABLED:
            logger.save_temp_file(best_chnl.generate_preamble())
            logger.save_temp_file(best_chnl.yRx)
        if logger.LOG_ENABLED:
            fig = best_chnl.visualize()
            logger.log_image(
                fig,
                f"DynamicDecoder[{self.id}]: New Channel Detected",
                img_name=f"decoder[{self.id}]_best_chnl",
            )

        self._learn_energy_timing_from_accepted_channel(best_chnl)
        self._learn_candidate_waveform_correction(
            best_chnl,
            best_combination,
            start_pos,
        )
        new_chnl = ChannelPredictionItem(
            best_chnl,
            start_pos,
            len(self.yRx),
        )
        if Settings.SEED_DETECTED_CHANNEL_PREFIX_ENABLED:
            known_prefix = best_chnl.preamble_bits + Settings.CHECK_CODE
            new_chnl.seed_known_prefix(known_prefix)
            self._print(
                f"Seeded detected channel with known prefix "
                f"len={len(known_prefix)}, pred_end={new_chnl.pred_end}"
            )

        self._log(f"New signal detected at t={start_pos} with mse={best_mse:.6f}")
        self._print(f"New signal detected at t={start_pos} with mse={best_mse:.6f}")

        if state_id is not None:
            new_chnl.prev_state_id = state_id

        self.chnl_pred_list.append(new_chnl)

        return True

    def _learn_energy_timing_from_accepted_channel(self, channel):
        """Use trusted early accepted channels to calibrate energy scoring."""
        if self.energy_scorer is None:
            return False
        channel_index = len(self.chnl_pred_list) + 1
        learned = self.energy_scorer.learn_from_channel(
            channel,
            channel_index=channel_index,
        )
        if learned:
            self._print(
                f"Energy timing learner updated from channel {channel_index}: "
                f"events={self.energy_scorer.training_events}, "
                f"updates={self.energy_scorer.pairwise_updates}"
            )
            if Settings.ENERGY_LEARNER_VERBOSE:
                weights = ", ".join(
                    f"{name}={value:.3f}"
                    for name, value in self.energy_scorer.weights.items()
                )
                self._print(f"Energy timing learner weights: {weights}")
        return learned

    def _augment_candidate_discovery_quality(
        self,
        quality,
        chnl_info,
        combination,
        start_pos,
        trigger_t,
    ):
        """Add discovery-layer onset and counterfactual validation metrics."""
        if quality is None or chnl_info is None or combination is None:
            return quality

        quality = dict(quality)
        start_pos = int(start_pos)
        trigger_t = int(trigger_t)
        interval = max(1, int(getattr(chnl_info, "interval", 1)))
        quality["start_pos"] = start_pos
        quality["trigger_t"] = trigger_t
        quality["early_start_intervals"] = max(
            0.0,
            float(trigger_t - start_pos) / float(interval),
        )

        try:
            background = self._candidate_background(combination)
            residual = np.asarray(self.yRx - background, dtype=float)
        except Exception:
            return quality

        eps = 1e-12
        onset_window = max(
            interval,
            min(3 * interval, int(getattr(chnl_info, "sig_end", interval))),
        )
        pre_low = max(0, start_pos - onset_window)
        pre_high = max(0, min(len(residual), start_pos))
        post_low = max(0, min(len(residual), start_pos))
        post_high = min(len(residual), start_pos + onset_window)

        def positive_rms(segment):
            if len(segment) == 0:
                return 0.0
            positive = np.maximum(np.asarray(segment, dtype=float), 0.0)
            return float(np.sqrt(np.mean(positive * positive)))

        pre_energy = positive_rms(residual[pre_low:pre_high])
        post_energy = positive_rms(residual[post_low:post_high])
        quality["onset_pre_energy"] = pre_energy
        quality["onset_post_energy"] = post_energy
        quality["onset_contrast"] = post_energy / max(pre_energy, eps)

        try:
            prefix = chnl_info.preamble_bits + Settings.CHECK_CODE
            prefix_wave = chnl_info.generate_wave_prediction(
                prefix,
                include_correction=False,
            )
        except Exception:
            prefix_wave = np.array([], dtype=float)

        validation_intervals = max(
            1,
            int(Settings.RESIDUAL_DISCOVERY_COUNTERFACTUAL_INTERVALS),
        )
        validation_len = validation_intervals * interval
        if len(prefix_wave) > 0:
            validation_len = max(validation_len, len(prefix_wave))
        val_start = max(0, min(len(residual), trigger_t))
        val_end = min(len(residual), val_start + validation_len)
        trigger_improvement = 0.0
        trigger_after_mse = float("inf")
        trigger_baseline_mse = float("inf")
        trigger_template_coverage = 0.0
        if val_end > val_start and len(prefix_wave) > 0:
            template = np.zeros(val_end - val_start, dtype=float)
            rel = start_pos - val_start
            src_start = max(0, -rel)
            dst_start = max(0, rel)
            seg_len = min(
                len(prefix_wave) - src_start,
                len(template) - dst_start,
            )
            if seg_len > 0:
                template[dst_start:dst_start + seg_len] = (
                    prefix_wave[src_start:src_start + seg_len]
                )
            observed = residual[val_start:val_end]
            trigger_baseline_mse = float(np.mean(observed * observed))
            after = observed - template
            trigger_after_mse = float(np.mean(after * after))
            trigger_improvement = (
                (trigger_baseline_mse - trigger_after_mse)
                / max(trigger_baseline_mse, eps)
            )
            trigger_template_coverage = float(
                np.mean(np.abs(template) > eps)
            )

        quality["counterfactual_trigger_baseline_mse"] = trigger_baseline_mse
        quality["counterfactual_trigger_after_mse"] = trigger_after_mse
        quality["counterfactual_trigger_improvement"] = trigger_improvement
        quality["counterfactual_trigger_template_coverage"] = (
            trigger_template_coverage
        )
        return quality

    def _candidate_background(self, combination):
        """Reconstruct known channels for one extended-bit combination."""
        background = np.zeros_like(self.yRx, dtype=np.float64)
        for index, bit_sequence in enumerate(combination):
            if index >= len(self.chnl_pred_list):
                break
            background += self.chnl_pred_list[index].generate_waveform_from_bits(
                bit_sequence
            )
        return background

    def _refine_candidate_start(
        self,
        chnl_info,
        combination,
        initial_start,
        adaptive_profile=None,
        min_start=None,
        trigger_t=None,
    ):
        """Align the winning candidate using its known synchronization prefix."""
        background = self._candidate_background(combination)
        radius_intervals = Settings.RESIDUAL_CANDIDATE_START_RADIUS_INTERVALS
        if (
            len(self.chnl_pred_list)
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            radius_intervals = max(
                radius_intervals,
                Settings.RESIDUAL_LATE_CANDIDATE_START_RADIUS_INTERVALS,
            )
        radius = radius_intervals * chnl_info.interval
        low = max(0, int(initial_start) - radius)
        if (
            min_start is not None
            and len(self.chnl_pred_list)
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            low = max(low, int(min_start))
        high = min(len(self.yRx) - 1, int(initial_start) + radius)

        best_start = int(initial_start)
        best_quality = self._fit_and_score_candidate_prefix(
            chnl_info,
            best_start,
            background,
            adaptive_profile,
        )
        best_quality["search_start"] = int(min_start) if min_start is not None else int(initial_start)
        if trigger_t is not None:
            best_quality["trigger_t"] = int(trigger_t)
            best_quality = self._augment_candidate_discovery_quality(
                best_quality,
                chnl_info,
                combination,
                best_start,
                int(trigger_t),
            )
        best_key = self._candidate_refinement_key(best_quality)
        for candidate_start in range(low, high + 1):
            quality = self._fit_and_score_candidate_prefix(
                chnl_info,
                candidate_start,
                background,
                adaptive_profile,
            )
            quality["search_start"] = int(min_start) if min_start is not None else int(initial_start)
            if trigger_t is not None:
                quality["trigger_t"] = int(trigger_t)
                quality = self._augment_candidate_discovery_quality(
                    quality,
                    chnl_info,
                    combination,
                    candidate_start,
                    int(trigger_t),
                )
            key = self._candidate_refinement_key(quality)
            if key < best_key:
                best_key = key
                best_start = candidate_start
                best_quality = quality

        self._log(
            f"Refined candidate start {initial_start} -> {best_start}; "
            f"quality={best_quality}"
        )
        return best_start, best_quality

    def _candidate_refinement_key(self, quality):
        """Sort key for local start refinement."""
        if (
            Settings.RESIDUAL_DISCOVERY_CONFIRMATION_ENABLED
            and Settings.RESIDUAL_DISCOVERY_MULTI_HYPOTHESIS_ENABLED
            and len(self.chnl_pred_list)
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
            and "counterfactual_trigger_improvement" in quality
        ):
            return (
                not self._discovery_candidate_passes_confirmation(quality),
                -quality.get("counterfactual_trigger_improvement", 0.0),
                -quality.get("onset_contrast", 0.0),
                quality.get("early_start_intervals", 0.0),
                quality.get("pre_start_energy_ratio", 0.0),
                self._candidate_quality_key(quality),
            )
        return self._candidate_quality_key(quality)

    def _candidate_quality_key(
        self,
        quality,
        known_channel_count=None,
        channel_mse=None,
    ):
        """Sort key for candidate prefix alignment quality."""
        if known_channel_count is None:
            known_channel_count = len(self.chnl_pred_list)
        return self._candidate_quality_key_static(
            quality,
            known_channel_count=known_channel_count,
            channel_mse=channel_mse,
        )

    @staticmethod
    def _candidate_quality_key_static(
        quality,
        known_channel_count,
        channel_mse=None, *, scorer_mode=None,
    ):
        """Sort key for candidate prefix alignment quality."""
        if (
            known_channel_count
            >= Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            if (scorer_mode or Settings.RESIDUAL_CANDIDATE_SCORER_MODE) == "vote":
                vote = DynamicDecoder._candidate_vote_score_static(quality)
                use_interval_filter = (
                    Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_FILTER_ENABLED
                    and known_channel_count
                    >= int(Settings.CHANNEL_ESTIMATION_EXTREMA_PAIRWISE_APPLY_MIN_CHANNEL) - 1
                )
                interval_filter_rank = (
                    int(quality.get("interval_filter_rank", 10 ** 9))
                    if use_interval_filter
                    else 0
                )
                interval_filter_score = (
                    float(quality.get("interval_filter_score", float("-inf")))
                    if use_interval_filter
                    else 0.0
                )
                if use_interval_filter:
                    return (
                        quality["template_corr"] <= 0.0,
                        -vote["total"],
                        -vote["structural"],
                        -vote["template"],
                        -vote["ctpt"],
                        -vote["mse"],
                        vote["causal_penalty"],
                        quality["improvement_ratio"] < 0.0,
                        quality["prefix_mse"],
                        float("inf") if channel_mse is None else channel_mse,
                    )
                return (
                    quality["improvement_ratio"] < 0.0,
                    quality["template_corr"] <= 0.0,
                    interval_filter_rank > 1,
                    -vote["total"],
                    -vote["structural"],
                    -vote["template"],
                    -vote["ctpt"],
                    -vote["mse"],
                    vote["causal_penalty"],
                    quality["prefix_mse"],
                    float("inf") if channel_mse is None else channel_mse,
                )
            if Settings.RESIDUAL_TRANSFORM_SYNC_RANKING_ENABLED:
                if (
                    known_channel_count
                    < Settings.RESIDUAL_TRANSFORM_SYNC_MIN_KNOWN_CHANNELS
                ):
                    return (
                        quality["prefix_mse"],
                        -quality["improvement_ratio"],
                    )
                return (
                    quality["improvement_ratio"] < 0.0,
                    quality["template_corr"] <= 0.0,
                    -quality.get("transform_sync_score", float("-inf")),
                    -quality.get("preamble_hit_fraction", 0.0),
                    -quality.get("preamble_energy_ratio", 0.0),
                    -quality.get("preamble_energy_floor", 0.0),
                    quality.get("pre_start_energy_ratio", float("inf")),
                    quality.get("adaptive_score", float("inf")),
                    -quality.get("ctpt_score", float("-inf")),
                    -quality.get("template_corr", 0.0),
                    -quality.get("template_projection", 0.0),
                    -quality["improvement_ratio"],
                    quality["prefix_mse"],
                )
            return (
                quality["improvement_ratio"] < 0.0,
                quality["template_corr"] <= 0.0,
                quality["adaptive_score"],
                -quality["preamble_energy_ratio"],
                -quality["preamble_energy_floor"],
                -quality["preamble_hit_fraction"],
                quality["pre_start_energy_ratio"],
                -quality["template_corr"],
                -quality["template_projection"],
                -quality["improvement_ratio"],
                quality["prefix_mse"],
            )
        return (
            quality["prefix_mse"],
            -quality["improvement_ratio"],
        )

    @staticmethod
    def _candidate_vote_score_static(quality):
        """Return six-model weighted-vote components; larger is better.

        Voters:
        1. structural: raw-positive preamble 1/0 support.
        2. template: positive template alignment.
        3. ctpt: counterfactual template projection.
        4. adaptive: run-local amplitude/noise profile.
        5. mse: residual improvement.
        6. causal: pre-start/early-start plausibility.
        """
        weights = Settings.RESIDUAL_VOTE_MODEL_WEIGHTS
        eps = 1e-12
        structural = (
            np.log1p(max(float(quality.get("preamble_energy_ratio", 0.0)), 0.0))
            + float(quality.get("preamble_hit_fraction", 0.0))
            + float(quality.get("preamble_energy_floor", 0.0))
        )
        template = (
            float(quality.get("template_corr", 0.0))
            + 0.02 * np.log1p(max(float(quality.get("template_projection", 0.0)), 0.0))
        )
        ctpt = (
            float(quality.get("ctpt_score", 0.0))
            + 0.5 * float(quality.get("ctpt_mse_gain", 0.0))
            - 0.25 * max(float(quality.get("ctpt_over_subtract_ratio", 0.0)), 0.0)
            - 0.15 * max(float(quality.get("ctpt_leakage_ratio", 0.0)), 0.0)
        )
        adaptive_score = float(quality.get("adaptive_score", float("inf")))
        adaptive = -adaptive_score if np.isfinite(adaptive_score) else 0.0
        prefix_mse = float(quality.get("prefix_mse", 0.0))
        mse = (
            float(quality.get("improvement_ratio", 0.0))
            - 0.01 * np.log1p(max(prefix_mse, 0.0))
        )
        early = max(float(quality.get("early_start_intervals", 0.0)), 0.0)
        pre_start = max(float(quality.get("pre_start_energy_ratio", 0.0)), 0.0)
        onset = float(quality.get("onset_contrast", 0.0))
        onset_bonus = 0.1 * np.log1p(max(onset, 0.0)) if onset > 0 else 0.0
        causal_penalty = pre_start + 0.25 * early
        causal = onset_bonus - causal_penalty

        total = (
            float(weights.get("structural", 1.0)) * structural
            + float(weights.get("template", 0.7)) * template
            + float(weights.get("ctpt", 0.55)) * ctpt
            + float(weights.get("adaptive", 0.45)) * adaptive
            + float(weights.get("mse", 0.35)) * mse
            + float(weights.get("causal", 0.6)) * causal
        )
        if not np.isfinite(total):
            total = -1.0 / eps
        return {
            "total": float(total),
            "structural": float(structural),
            "template": float(template),
            "ctpt": float(ctpt),
            "adaptive": float(adaptive),
            "mse": float(mse),
            "causal": float(causal),
            "causal_penalty": float(causal_penalty),
        }

    def _build_adaptive_score_profile(self, abnorml_t):
        """Learn local amplitude/noise scales from accepted channels.

        This is deliberately lightweight and deterministic: accepted channel
        templates provide the expected one-pulse amplitude scale, while the
        current residual before the trigger provides the local noise floor and
        negative-residual scale.
        """
        if not Settings.RESIDUAL_ADAPTIVE_SCORER_ENABLED:
            return None
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_ADAPTIVE_SCORER_MIN_KNOWN_CHANNELS
        ):
            return None

        one_peaks = []
        for chnl_item in self.chnl_pred_list:
            try:
                bit_wave = np.asarray(
                    chnl_item.generate_bit_waveform(1),
                    dtype=float,
                )
            except Exception:
                continue
            if len(bit_wave) == 0:
                continue
            peak = float(np.max(np.maximum(bit_wave, 0.0)))
            if peak > 0:
                one_peaks.append(peak)

        if one_peaks:
            one_peak_median = float(np.median(one_peaks))
            one_peak_iqr = float(
                np.percentile(one_peaks, 75)
                - np.percentile(one_peaks, 25)
            )
        else:
            one_peak_median = 1.0
            one_peak_iqr = 1.0

        base_waveform = np.zeros_like(self.yRx, dtype=np.float64)
        for chnl_item in self.chnl_pred_list:
            base_waveform += chnl_item.pred

        max_interval = max(
            [chnl.interval for chnl in self.chnl_pred_list] or [1]
        )
        lookback = max(4 * max_interval, 120)
        end = min(len(self.yRx), max(0, int(abnorml_t)))
        start = max(0, end - lookback)
        if end > start:
            residual = self.yRx[start:end] - base_waveform[start:end]
        else:
            residual = self.yRx - base_waveform

        residual = np.asarray(residual, dtype=float)
        positive = np.maximum(residual, 0.0)
        negative = np.maximum(-residual, 0.0)
        positive_samples = positive[positive > 0]
        residual_noise_floor = (
            float(np.percentile(positive_samples, 75))
            if len(positive_samples) > 0
            else 0.0
        )
        negative_p90 = (
            float(np.percentile(negative, 90))
            if len(negative) > 0
            else 0.0
        )
        residual_mse_floor = (
            float(np.mean(residual * residual))
            if len(residual) > 0
            else one_peak_median * one_peak_median
        )

        return {
            "one_peak_median": max(one_peak_median, 1e-12),
            "one_peak_iqr": max(one_peak_iqr, 1e-12),
            "residual_noise_floor": max(residual_noise_floor, 1e-12),
            "negative_p90": max(negative_p90, 1e-12),
            "residual_mse_floor": max(residual_mse_floor, 1e-12),
        }

    def _candidate_passes_new_signal_acceptance(
        self,
        quality,
        min_improvement_ratio,
    ):
        """Return whether a candidate has enough evidence to be committed."""
        if quality is None:
            return False

        if not Settings.RESIDUAL_FINAL_ACCEPTANCE_GATE_ENABLED:
            return True

        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return quality["improvement_ratio"] >= min_improvement_ratio

        if quality["improvement_ratio"] < min_improvement_ratio:
            return False

        if not self._discovery_candidate_passes_confirmation(quality):
            return False

        if self._late_counterfactual_candidate_is_confident(quality):
            return True

        if self._late_structural_candidate_is_confident(quality):
            return True

        return self._candidate_passes_final_acceptance_gate(quality)

    @staticmethod
    def _candidate_passes_final_acceptance_gate(quality):
        """Apply the optional one-switch final fallback gate."""
        return (
            quality.get("template_corr", 0.0) > 0.0
            and quality.get("pre_start_energy_ratio", 0.0) <= 0.5
            and quality.get("preamble_hit_fraction", 0.0) >= 0.75
            and quality.get("preamble_energy_ratio", 0.0) >= 1.25
            and quality.get("preamble_energy_floor", 0.0) >= 0.2
        )

    def _discovery_candidate_passes_confirmation(self, quality):
        """Apply discovery-layer causal/onset/counterfactual constraints."""
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return True
        if not Settings.RESIDUAL_DISCOVERY_CONFIRMATION_ENABLED:
            return True

        early_intervals = quality.get("early_start_intervals", 0.0)
        if (
            Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS is not None
            and early_intervals
            > Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS
        ):
            return False

        if Settings.RESIDUAL_DISCOVERY_ONSET_CONTRAST_ENABLED:
            if (
                quality.get("onset_contrast", 0.0)
                < Settings.RESIDUAL_DISCOVERY_MIN_ONSET_CONTRAST
            ):
                return False

        if Settings.RESIDUAL_DISCOVERY_COUNTERFACTUAL_ENABLED:
            if quality.get("counterfactual_trigger_template_coverage", 0.0) <= 0:
                return False
            if (
                quality.get("counterfactual_trigger_improvement", 0.0)
                < Settings.RESIDUAL_DISCOVERY_MIN_TRIGGER_IMPROVEMENT
            ):
                return False
        return True

    def _late_counterfactual_candidate_is_confident(self, quality):
        """Accept late candidates that explain the original anomaly trigger."""
        if not Settings.RESIDUAL_DISCOVERY_CONFIRMATION_ENABLED:
            return False
        if not Settings.RESIDUAL_DISCOVERY_COUNTERFACTUAL_ACCEPT_ENABLED:
            return False
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return False
        if quality is None:
            return False
        return (
            quality.get("template_corr", 0.0) > 0.0
            and quality.get("counterfactual_trigger_improvement", 0.0)
            >= Settings.RESIDUAL_DISCOVERY_MIN_TRIGGER_IMPROVEMENT
            and quality.get("onset_contrast", 0.0)
            >= Settings.RESIDUAL_DISCOVERY_MIN_ONSET_CONTRAST
            and quality.get("early_start_intervals", 0.0)
            <= Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS
            and quality.get("preamble_hit_fraction", 0.0)
            >= Settings.RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_HIT_FRACTION
            and quality.get("preamble_energy_floor", 0.0)
            >= Settings.RESIDUAL_DISCOVERY_COUNTERFACTUAL_MIN_ENERGY_FLOOR
        )

    def _late_structural_candidate_is_confident(self, quality):
        """Allow late candidates with strong synchronization-head evidence."""
        if not Settings.RESIDUAL_LATE_STRUCTURAL_ACCEPT_ENABLED:
            return False
        if (
            len(self.chnl_pred_list)
            < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN
        ):
            return False
        if quality is None:
            return False
        if (
            Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS is not None
            and quality.get("early_start_intervals", 0.0)
            > Settings.RESIDUAL_DISCOVERY_MAX_EARLY_START_INTERVALS
        ):
            return False
        return (
            quality.get("template_corr", 0.0) > 0.0
            and quality.get("pre_start_energy_ratio", 0.0)
            <= Settings.RESIDUAL_LATE_ACCEPT_MAX_PRE_START_ENERGY_RATIO
            and quality.get("preamble_hit_fraction", 0.0)
            >= Settings.RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_HIT_FRACTION
            and quality.get("preamble_energy_ratio", 0.0)
            >= Settings.RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_RATIO
            and quality.get("preamble_energy_floor", 0.0)
            >= Settings.RESIDUAL_LATE_STRUCTURAL_ACCEPT_MIN_ENERGY_FLOOR
        )

    def _save_candidate_diagnostic_plot(
        self,
        chnl_info,
        combination,
        start_pos,
        trigger_t,
        quality,
    ):
        """Save a diagnostic plot for late new-signal candidates."""
        if not Settings.DECODER_DIAGNOSTIC_PLOTS_ENABLED:
            return
        if len(self.chnl_pred_list) < Settings.RESIDUAL_REESTIMATE_KNOWN_CHANNELS_MIN:
            return
        if chnl_info is None or combination is None:
            return

        try:
            import matplotlib.pyplot as plt

            out_dir = Path(Settings.DECODER_DIAGNOSTIC_PLOTS_DIR)
            out_dir.mkdir(parents=True, exist_ok=True)

            background = self._candidate_background(combination)
            prefix = chnl_info.preamble_bits + Settings.CHECK_CODE
            prefix_wave = chnl_info.generate_wave_prediction(
                prefix,
                include_correction=False,
            )
            prefix_length = len(prefix_wave)
            start = max(0, int(start_pos) - 2 * chnl_info.interval)
            end = min(
                len(self.yRx),
                int(start_pos) + prefix_length + 3 * chnl_info.interval,
            )
            if end <= start:
                return

            x = np.arange(start, end)
            residual = self.yRx[start:end] - background[start:end]
            template = np.zeros(end - start, dtype=float)
            rel = int(start_pos) - start
            if rel < len(template):
                src_start = max(0, -rel)
                dst_start = max(0, rel)
                seg_len = min(
                    len(prefix_wave) - src_start,
                    len(template) - dst_start,
                )
                if seg_len > 0:
                    template[dst_start:dst_start + seg_len] = (
                        prefix_wave[src_start:src_start + seg_len]
                    )

            fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
            axes[0].plot(x, self.yRx[start:end], label="mixed")
            axes[0].plot(x, background[start:end], label="known-channel background")
            axes[0].axvline(trigger_t, color="purple", linestyle=":", label="trigger")
            axes[0].axvline(start_pos, color="red", linestyle="--", label="candidate start")
            axes[0].legend()
            axes[0].set_title(
                f"Decoder late candidate #{self.id}: trigger={trigger_t}, "
                f"start={start_pos}, interval={chnl_info.interval}"
            )

            axes[1].plot(x, residual, label="actual decoder residual")
            axes[1].plot(x, template, label="candidate known-prefix template", alpha=0.8)
            axes[1].axvline(start_pos, color="red", linestyle="--")
            for offset in getattr(chnl_info, "preamble_peak_offsets", []):
                axes[1].axvline(
                    start_pos + offset * chnl_info.interval,
                    color="orange",
                    alpha=0.25,
                )
            axes[1].legend()

            axes[2].plot(x, residual - template, label="residual - candidate template")
            axes[2].axhline(0, color="black", linewidth=0.8)
            axes[2].legend()
            axes[2].text(
                0.01,
                0.90,
                f"quality={quality}",
                transform=axes[2].transAxes,
                fontsize=9,
                va="top",
            )

            for ax in axes:
                ax.grid(True, alpha=0.25)
            fig.tight_layout()
            out_path = out_dir / (
                f"decoder_candidate_d{self.id}_known{len(self.chnl_pred_list)}_"
                f"trigger{int(trigger_t)}_start{int(start_pos)}_"
                f"interval{int(chnl_info.interval)}.png"
            )
            fig.savefig(out_path, dpi=180)
            plt.close(fig)
            self._print(f"Saved decoder candidate diagnostic plot: {out_path}")
        except Exception as exc:
            self._log(
                f"Failed to save decoder candidate diagnostic plot: {exc}",
                level="WARNING",
            )

    def _reestimate_candidate_after_refinement(
        self,
        combination,
        refined_start,
        interval_hint,
        adaptive_profile=None,
    ):
        """Re-fit a late new-channel template after start refinement.

        A late trigger can estimate the correct interval from the tail of a
        preamble, then the start-refinement pass may shift the candidate back
        by several symbols.  In that case the original channel template was
        learned from the wrong residual window.  Re-estimating from the
        refined global start keeps the template and accepted start aligned.
        """
        if combination is None:
            return None

        start = max(0, int(refined_start))
        if start >= len(self.yRx):
            return None

        background = self._candidate_background(combination)
        residual = self.yRx[start:] - background[start:]
        if len(residual) <= 0:
            return None

        try:
            filtered = self.signal_processor.kalman_filter(residual)
            filtered = self.signal_processor.adaptive_threshold_filter(filtered)
            filtered = self.signal_processor.retain_peak_points_filter(
                peak_points_num=(
                    self.stationary_processor.n_peak
                    + Settings.PEAK_POINT_EXCE_CUT
                ),
                yrx_data=filtered,
            )
            interval_args = self._new_signal_interval_spec(
                self.chnl_pred_list
            )
            chnl_info, mse = self.stationary_processor.estimate_channel(
                residual,
                filtered,
                interval_dev=0,
                start_pos_dev=0,
                channel_index=len(self.chnl_pred_list) + 1,
                **interval_args,
            )
        except Exception as exc:
            self._log(
                f"Refined candidate re-estimation failed: {exc}",
                level="WARNING",
            )
            return None

        if chnl_info is None or mse == float("inf"):
            return None

        if abs(chnl_info.interval - interval_hint) > max(2, interval_hint // 4):
            self._log(
                f"Discarding refined re-estimation with interval "
                f"{chnl_info.interval}; expected near {interval_hint}",
                level="WARNING",
            )
            return None

        # ``estimate_channel`` can use a negative local start offset while
        # fitting key points.  The offset is already baked into the fitted
        # template via ``key_point1``; applying it again to the global
        # ChannelPredictionItem start would double-count the correction and
        # shift late candidates too early.  Positive offsets still mean the
        # useful waveform begins after the chosen refined window.
        local_start = int(getattr(chnl_info, "start_pos", 0))
        global_start = start + max(0, local_start)
        quality = self._fit_and_score_candidate_prefix(
            chnl_info,
            global_start,
            background,
            adaptive_profile,
        )
        return chnl_info, mse, global_start, quality

    def _fit_and_score_candidate_prefix(
        self,
        chnl_info,
        start_pos,
        background,
        adaptive_profile=None,
    ):
        return self._fit_and_score_candidate_prefix_static(
            self.yRx,
            chnl_info,
            start_pos,
            background,
            adaptive_profile,
        )

    @staticmethod
    def _fit_and_score_candidate_prefix_static(
        yRx,
        chnl_info,
        start_pos,
        background,
        adaptive_profile=None,
    ):
        """Fit deterministic prefix residual and measure explained energy."""
        prefix = chnl_info.preamble_bits + Settings.CHECK_CODE
        prefix_length = (
            (len(prefix) - 1) * chnl_info.interval + chnl_info.sig_end
        )
        end_pos = min(len(yRx), start_pos + prefix_length)
        if start_pos < 0 or end_pos <= start_pos:
            return {
                "baseline_mse": float("inf"),
                "prefix_mse": float("inf"),
                "improvement_ratio": float("-inf"),
                "template_corr": 0.0,
                "template_projection": 0.0,
                "preamble_hit_fraction": 0.0,
                "preamble_energy_ratio": 0.0,
                "preamble_energy_floor": 0.0,
                "pre_start_energy_ratio": float("inf"),
                "adaptive_score": float("inf"),
                "adaptive_amplitude_error": float("inf"),
                "adaptive_zero_leakage": float("inf"),
                "adaptive_negative_ratio": float("inf"),
                "adaptive_normalized_mse": float("inf"),
                "transform_sync_score": float("-inf"),
                "transform_structural_score": float("-inf"),
                "ctpt_score": float("-inf"),
                "ctpt_mse_gain": float("-inf"),
                "ctpt_over_subtract_ratio": float("inf"),
                "ctpt_leakage_ratio": float("inf"),
                "ctpt_projection_norm": 0.0,
                "ctpt_alpha": 0.0,
                "start_pos": start_pos,
            }

        observed = yRx[start_pos:end_pos] - background[start_pos:end_pos]
        prefix_wave = chnl_info.generate_wave_prediction(
            prefix,
            include_correction=False,
        )
        prefix_wave = prefix_wave[:len(observed)]
        baseline_mse = float(np.mean(observed * observed))
        prefix_mse = float(np.mean((observed - prefix_wave) ** 2))
        improvement_ratio = (
            (baseline_mse - prefix_mse) / max(baseline_mse, 1e-12)
        )
        template_corr, template_projection = (
            DynamicDecoder._score_prefix_template_alignment(
                observed,
                prefix_wave,
            )
        )
        (
            preamble_hit_fraction,
            preamble_energy_ratio,
            preamble_energy_floor,
            preamble_peak_mean,
        ) = DynamicDecoder._score_preamble_pulse_structure(
            observed,
            chnl_info,
            prefix,
        )
        pre_start_energy_ratio = (
            DynamicDecoder._score_pre_start_residual_energy(
                yRx,
                background,
                start_pos,
                chnl_info,
                preamble_peak_mean,
            )
        )
        adaptive_metrics = DynamicDecoder._score_adaptive_prefix_quality(
            observed,
            prefix_wave,
            chnl_info,
            prefix,
            prefix_mse,
            adaptive_profile,
        )
        transform_metrics = DynamicDecoder._score_transform_sync_quality(
            observed,
            prefix_wave,
            preamble_hit_fraction,
            preamble_energy_ratio,
            preamble_energy_floor,
            pre_start_energy_ratio,
        )
        interval_filter_score = float(
            getattr(
                chnl_info,
                "extrema_pairwise_interval_score",
                float("-inf"),
            )
        )
        interval_filter_rank = int(
            getattr(
                chnl_info,
                "extrema_pairwise_interval_rank",
                10 ** 9,
            )
        )
        return {
            "baseline_mse": baseline_mse,
            "prefix_mse": prefix_mse,
            "improvement_ratio": improvement_ratio,
            "template_corr": template_corr,
            "template_projection": template_projection,
            "preamble_hit_fraction": preamble_hit_fraction,
            "preamble_energy_ratio": preamble_energy_ratio,
            "preamble_energy_floor": preamble_energy_floor,
            "pre_start_energy_ratio": pre_start_energy_ratio,
            **adaptive_metrics,
            **transform_metrics,
            "interval_filter_score": interval_filter_score,
            "interval_filter_rank": interval_filter_rank,
            "interval_filter_best_interval": int(
                getattr(chnl_info, "extrema_pairwise_best_interval", 0)
            ),
            "interval_filter_best_score": float(
                getattr(
                    chnl_info,
                    "extrema_pairwise_best_score",
                    float("-inf"),
                )
            ),
            "start_pos": start_pos,
        }

    @staticmethod
    def _score_transform_sync_quality(
        observed,
        prefix_wave,
        preamble_hit_fraction,
        preamble_energy_ratio,
        preamble_energy_floor,
        pre_start_energy_ratio,
    ):
        """Score candidate synchrony in a projection/counterfactual domain.

        This is intentionally not a replacement for the existing residual MSE.
        It asks a different question: does a positive, scaled version of the
        candidate prefix template explain support-local residual energy without
        creating large negative residuals or relying on off-template leakage?
        """
        observed = np.asarray(observed, dtype=float)
        prefix_wave = np.asarray(prefix_wave, dtype=float)
        default = {
            "transform_sync_score": float("-inf"),
            "transform_structural_score": float("-inf"),
            "ctpt_score": float("-inf"),
            "ctpt_mse_gain": float("-inf"),
            "ctpt_over_subtract_ratio": float("inf"),
            "ctpt_leakage_ratio": float("inf"),
            "ctpt_projection_norm": 0.0,
            "ctpt_alpha": 0.0,
        }
        if len(observed) == 0 or len(prefix_wave) == 0:
            return default

        length = min(len(observed), len(prefix_wave))
        observed = observed[:length]
        template = np.maximum(prefix_wave[:length], 0.0)
        if len(template) == 0:
            return default
        template_peak = float(np.max(template))
        template_norm_sq = float(np.dot(template, template))
        if template_peak <= 1e-12 or template_norm_sq <= 1e-12:
            return default

        observed_pos = np.maximum(observed, 0.0)
        support = template > 0.05 * template_peak
        if not np.any(support):
            return default

        alpha = max(
            0.0,
            float(np.dot(observed_pos, template) / max(template_norm_sq, 1e-12)),
        )
        fitted = alpha * template
        after = observed - fitted

        support_before = observed[support]
        support_after = after[support]
        support_pos_mean = float(np.mean(observed_pos[support]))
        support_fit_mean = float(np.mean(fitted[support]))
        support_after_neg = float(np.mean(np.maximum(-support_after, 0.0)))
        support_neg = float(np.mean(np.maximum(-support_before, 0.0)))
        outside = ~support
        outside_pos = (
            float(np.mean(observed_pos[outside]))
            if np.any(outside)
            else 0.0
        )

        baseline_mse = float(np.mean(support_before * support_before))
        after_mse = float(np.mean(support_after * support_after))
        mse_gain = (baseline_mse - after_mse) / max(baseline_mse, 1e-12)
        projection_norm = float(np.dot(observed_pos, template)) / max(
            float(np.linalg.norm(observed_pos) * np.linalg.norm(template)),
            1e-12,
        )
        leakage_ratio = outside_pos / max(support_pos_mean, 1e-12)
        over_subtract_ratio = support_after_neg / max(support_pos_mean, 1e-12)
        support_fit_ratio = support_fit_mean / max(support_pos_mean, 1e-12)

        structural_score = (
            np.log1p(max(float(preamble_energy_ratio), 0.0))
            + float(preamble_hit_fraction)
            + float(preamble_energy_floor)
            - 0.25 * max(float(pre_start_energy_ratio), 0.0)
        )
        ctpt_score = (
            projection_norm
            + 1.2 * mse_gain
            + 0.2 * np.log1p(alpha)
            - 0.9 * over_subtract_ratio
            - 0.35 * leakage_ratio
            - 0.2 * support_neg / max(support_pos_mean, 1e-12)
            - 0.15 * abs(1.0 - min(support_fit_ratio, 2.0))
        )
        # Raw structural coherence remains dominant because decoded residuals
        # can contain payload fragments that project well onto the generic
        # prefix template.  CTPT acts as a projection-domain tie-breaker.
        transform_sync_score = structural_score + 0.35 * ctpt_score

        return {
            "transform_sync_score": float(transform_sync_score),
            "transform_structural_score": float(structural_score),
            "ctpt_score": float(ctpt_score),
            "ctpt_mse_gain": float(mse_gain),
            "ctpt_over_subtract_ratio": float(over_subtract_ratio),
            "ctpt_leakage_ratio": float(leakage_ratio),
            "ctpt_projection_norm": float(projection_norm),
            "ctpt_alpha": float(alpha),
        }

    @staticmethod
    def _score_prefix_template_alignment(observed, prefix_wave):
        """Return shape-correlation metrics for a known prefix template.

        This score is intentionally independent of an absolute acceptance
        threshold.  It is used to rank candidate starts: true synchronization
        starts should have residual energy aligned with the positive pulse
        shape, while quiet windows should not win merely because their MSE is
        small.
        """
        observed = np.asarray(observed, dtype=float)
        prefix_wave = np.asarray(prefix_wave, dtype=float)
        if len(observed) == 0 or len(prefix_wave) == 0:
            return 0.0, 0.0

        length = min(len(observed), len(prefix_wave))
        observed = observed[:length]
        prefix_wave = prefix_wave[:length]

        observed_pos = np.maximum(observed, 0.0)
        template_pos = np.maximum(prefix_wave, 0.0)
        template_norm = float(np.linalg.norm(template_pos))
        observed_norm = float(np.linalg.norm(observed_pos))
        if template_norm <= 1e-12 or observed_norm <= 1e-12:
            return 0.0, 0.0

        dot = float(np.dot(observed_pos, template_pos))
        corr = dot / (observed_norm * template_norm)
        projection = dot / template_norm
        return corr, projection

    @staticmethod
    def _score_adaptive_prefix_quality(
        observed,
        prefix_wave,
        chnl_info,
        prefix_bits,
        prefix_mse,
        adaptive_profile,
    ):
        """Score a candidate relative to learned amplitude/noise scales."""
        default = {
            "adaptive_score": float("inf"),
            "adaptive_amplitude_error": float("inf"),
            "adaptive_zero_leakage": float("inf"),
            "adaptive_negative_ratio": float("inf"),
            "adaptive_normalized_mse": float("inf"),
        }
        if not Settings.RESIDUAL_ADAPTIVE_SCORER_ENABLED:
            return {
                **default,
                "adaptive_score": 0.0,
                "adaptive_amplitude_error": 0.0,
                "adaptive_zero_leakage": 0.0,
                "adaptive_negative_ratio": 0.0,
                "adaptive_normalized_mse": 0.0,
            }
        if adaptive_profile is None:
            return default

        observed = np.asarray(observed, dtype=float)
        if len(observed) == 0:
            return default

        interval = int(getattr(chnl_info, "interval", 0))
        key_point = int(
            round(float(getattr(chnl_info, "key_point1", [0])[0]))
        )
        if interval <= 0:
            return default

        radius = max(1, min(4, interval // 6))
        positive = np.maximum(observed, 0.0)
        negative = np.maximum(-observed, 0.0)

        one_support = []
        zero_support = []
        negative_support = []
        for bit_index, bit in enumerate(str(prefix_bits)):
            center = bit_index * interval + key_point
            if center >= len(observed):
                continue
            low = max(0, center - radius)
            high = min(len(observed), center + radius + 1)
            if high <= low:
                continue
            pos_peak = float(np.max(positive[low:high]))
            neg_peak = float(np.max(negative[low:high]))
            if bit == "1":
                one_support.append(pos_peak)
                negative_support.append(neg_peak)
            else:
                zero_support.append(pos_peak)

        if not one_support:
            return default

        one_support = np.asarray(one_support, dtype=float)
        one_mean = float(np.mean(one_support))
        zero_p75 = (
            float(np.percentile(zero_support, 75))
            if zero_support
            else 0.0
        )
        negative_mean = (
            float(np.mean(negative_support))
            if negative_support
            else 0.0
        )

        expected_peak = float(adaptive_profile["one_peak_median"])
        noise_floor = float(adaptive_profile["residual_noise_floor"])
        negative_scale = float(adaptive_profile["negative_p90"])
        mse_floor = float(adaptive_profile["residual_mse_floor"])
        eps = 1e-12

        amplitude_error = abs(
            np.log((one_mean + eps) / (expected_peak + eps))
        )
        zero_leakage = zero_p75 / max(expected_peak, noise_floor, eps)
        negative_ratio = negative_mean / max(negative_scale, eps)
        normalized_mse = float(prefix_mse) / max(mse_floor, eps)

        # Keep the score interpretable: lower is better.  MSE is deliberately
        # a small auxiliary term so it cannot dominate synchronization-head
        # amplitude and sign consistency.
        adaptive_score = (
            amplitude_error
            + zero_leakage
            + negative_ratio
            + 0.01 * normalized_mse
        )

        return {
            "adaptive_score": float(adaptive_score),
            "adaptive_amplitude_error": float(amplitude_error),
            "adaptive_zero_leakage": float(zero_leakage),
            "adaptive_negative_ratio": float(negative_ratio),
            "adaptive_normalized_mse": float(normalized_mse),
        }

    @staticmethod
    def _score_preamble_pulse_structure(observed, chnl_info, prefix_bits):
        """Score whether known-prefix 1-bit pulses have local peak support.

        The score is intentionally relative to the candidate residual window:
        late-stage residuals can contain background-subtraction artifacts whose
        absolute amplitude is large, so we compare expected 1-bit peak support
        against zero-bit/background support in the same known prefix instead of
        using a fixed amplitude threshold.
        """
        if not Settings.RESIDUAL_LATE_PREAMBLE_STRUCTURE_SCORING_ENABLED:
            return 0.0, 0.0, 0.0, 0.0

        observed = np.asarray(observed, dtype=float)
        if len(observed) == 0:
            return 0.0, 0.0, 0.0, 0.0

        prefix_bits = str(prefix_bits)
        interval = int(getattr(chnl_info, "interval", 0))
        key_point = int(
            round(
                float(
                    getattr(chnl_info, "key_point1", [0])[0]
                )
            )
        )
        if not prefix_bits or interval <= 0:
            return 0.0, 0.0, 0.0, 0.0

        observed_pos = np.maximum(observed, 0.0)
        radius = max(1, min(4, interval // 6))

        one_support = []
        zero_support = []
        for bit_index, bit in enumerate(prefix_bits):
            center = bit_index * interval + key_point
            if center >= len(observed_pos):
                continue
            low = max(0, center - radius)
            high = min(len(observed_pos), center + radius + 1)
            if high <= low:
                continue
            projection = float(np.max(observed_pos[low:high]))
            if bit == "1":
                one_support.append(projection)
            else:
                zero_support.append(projection)

        if not one_support:
            return 0.0, 0.0, 0.0, 0.0

        one_support = np.asarray(one_support, dtype=float)
        if zero_support:
            zero_background_support = float(np.percentile(zero_support, 75))
        else:
            zero_background_support = 0.0
        positive_samples = observed_pos[observed_pos > 0]
        if len(positive_samples) > 0:
            residual_background_support = float(
                np.percentile(positive_samples, 75)
            )
        else:
            residual_background_support = 0.0
        background_support = max(
            zero_background_support,
            residual_background_support,
        )

        one_mean = float(np.mean(one_support))
        one_floor = float(np.min(one_support))
        one_peak = float(np.max(one_support))
        eps = 1e-12

        # ``hit_fraction`` captures the amplitude-floor idea: every expected
        # preamble pulse should rise above the local non-pulse support.  It is
        # used only for ranking, not as a hard rejection threshold.
        hit_reference = max(background_support, 0.25 * one_peak)
        hit_fraction = float(np.mean(one_support > hit_reference))
        energy_ratio = one_mean / max(background_support, eps)
        energy_floor = one_floor / max(one_mean, eps)

        return hit_fraction, energy_ratio, energy_floor, one_mean

    @staticmethod
    def _score_pre_start_residual_energy(
        yRx,
        background,
        start_pos,
        chnl_info,
        reference_peak_energy,
    ):
        """Penalize candidates that start after strong unexplained energy."""
        if not Settings.RESIDUAL_LATE_PREAMBLE_STRUCTURE_SCORING_ENABLED:
            return 0.0

        interval = int(getattr(chnl_info, "interval", 0))
        if interval <= 0 or start_pos <= 0:
            return 0.0

        guard_len = max(
            interval,
            min(4 * interval, int(getattr(chnl_info, "sig_end", interval))),
        )
        low = max(0, int(start_pos) - guard_len)
        high = min(len(yRx), int(start_pos))
        if high <= low:
            return 0.0

        residual = np.asarray(yRx[low:high] - background[low:high], dtype=float)
        positive = np.maximum(residual, 0.0)
        if len(positive) == 0:
            return 0.0

        pre_energy = float(np.percentile(positive, 95))
        return pre_energy / max(float(reference_peak_energy), 1e-12)

    def _learn_candidate_waveform_correction(
        self,
        chnl_info,
        combination,
        start_pos,
    ):
        """Learn a new channel's deterministic residual from its known prefix."""
        if not Settings.RESIDUAL_CHANNEL_CORRECTION_ENABLED:
            return
        if not hasattr(chnl_info, "learn_waveform_correction"):
            return
        if combination is None:
            return

        background = self._candidate_background(combination)

        prefix = chnl_info.preamble_bits + Settings.CHECK_CODE
        prefix_length = (
            (len(prefix) - 1) * chnl_info.interval + chnl_info.sig_end
        )
        end_pos = min(len(self.yRx), start_pos + prefix_length)
        if start_pos < 0 or end_pos <= start_pos:
            return
        observed = (
            self.yRx[start_pos:end_pos]
            - background[start_pos:end_pos]
        )
        diagnostics = chnl_info.learn_waveform_correction(
            prefix,
            observed,
            learning_rate=(
                Settings.RESIDUAL_CANDIDATE_CORRECTION_LEARNING_RATE
            ),
            max_norm_ratio=(
                Settings.RESIDUAL_CANDIDATE_CORRECTION_MAX_NORM_RATIO
            ),
        )
        if diagnostics is not None:
            self._log(
                f"Learned candidate waveform correction at t={start_pos}: "
                f"{diagnostics}"
            )

    def _estimate_bit_in_chnl_list(self, chnl_item: ChannelPredictionItem, _chnl_end: int):
        """Estimate the next bit for one channel while accounting for overlap."""
        need_guess_bits_chnl = {}
        for other_chnl_item in self.chnl_pred_list:

            if other_chnl_item == chnl_item:
                continue
            k = max(0, (
                        _chnl_end - other_chnl_item.pred_end + other_chnl_item.interval - 1) // other_chnl_item.interval)
            if k == 0:
                continue
            possible_combinations = list(product([0, 1], repeat=k))
            need_guess_bits_chnl[other_chnl_item] = possible_combinations

        _bit, _err = self._estimate_bits(chnl_item, need_guess_bits_chnl)
        return _bit, _err

    def decode(self, MAX_SIGNAL_NUM = None, visualize=False):
        """Run the full dynamic decoding loop.

        Args:
            MAX_SIGNAL_NUM (int | None): Optional cap on the number of signals
                that may be tracked simultaneously.
            visualize (bool): Whether to display intermediate or final plots.

        Returns:
            list[str]: Decoded bit strings for all tracked channels.
        """
        SIGNAL_NUM = len(self.chnl_pred_list)
        self._log("Starting decode loop")

        IN_RESET_MODE = False
        NEW_SIGNAL_DETECT_VALUE = 0
        NEW_SIGNAL_STATE_ID = None
        DETECT_NEW_SIGNAL_FLAG =False
        NEED_TO_DETECT_NEW_SIGNAL = self.detect_new_signals
        NEW_SIGNAL_RETRY_AFTER = 0

        t = (
            0
            if self.detect_new_signals
            else min(item.start_pos for item in self.chnl_pred_list)
        )
        while t < len(self.yRx):
            self._update_decode_progress(t, SIGNAL_NUM)
            reset_state_id = None
            NEW_SIGNAL_reset_state_id = None
            assert(SIGNAL_NUM == len(self.chnl_pred_list)), f"Signal number mismatch: SIGNAL_NUM={SIGNAL_NUM}, len(chnl_pred_list)={len(self.chnl_pred_list)}"

            if NEED_TO_DETECT_NEW_SIGNAL:
                ALLOW_NEW_SIGNAL_DETECT = True
            else:
                ALLOW_NEW_SIGNAL_DETECT = False
            if t < NEW_SIGNAL_RETRY_AFTER:
                ALLOW_NEW_SIGNAL_DETECT = False

            for chnl_item in self.chnl_pred_list:
                if len(chnl_item.bits) <= len(chnl_item.preamble_bits) + len(Settings.CHECK_CODE):
                    ALLOW_NEW_SIGNAL_DETECT = False
                else:
                    chnl_item.prev_state_id = None

            for chnl_item in self.chnl_pred_list:
                _chnl_end = chnl_item.pred_end + chnl_item.interval

                if _chnl_end > len(self.yRx):
                    continue

                if _chnl_end <= t:
                    _bit, _err = self._estimate_bit_in_chnl_list(chnl_item, _chnl_end)

                    if _bit == -1 and _err == -1:
                        self._clear_status()
                        self._print("Decode ended")
                        self._log("Decode ended")
                        self.draw_signal(visualize=visualize)
                        return [item.bits for item in self.chnl_pred_list]

                    if self.detect_new_signals:
                        is_abnormal, _pb_value = chnl_item.detect_err(_err)
                    else:
                        is_abnormal, _pb_value = False, 0.0
                    self._log(
                        f"t={t}, channel={chnl_item.id}, bits={chnl_item.bits}, "
                        f"bit={_bit}, err={_err}, probability={_pb_value}"
                    )
                    self._update_decode_progress(
                        t,
                        SIGNAL_NUM,
                        channel_id=chnl_item.id,
                        err=_err,
                        probability=_pb_value,
                        abnormal=is_abnormal,
                    )

                    if (self.detect_new_signals
                            and not DETECT_NEW_SIGNAL_FLAG
                            and not IN_RESET_MODE):
                        if is_abnormal:
                            if NEW_SIGNAL_DETECT_VALUE == 0:
                                NEW_SIGNAL_STATE_ID = self.save_state(t, permanent=False)
                            if _pb_value >= Settings.SURE_ERR_PROB_THRESHOLD:
                                NEW_SIGNAL_DETECT_VALUE += 1
                            else:
                                NEW_SIGNAL_DETECT_VALUE += Settings.NEW_SIGNAL_DETECT_THRESHOLD

                            self._log(
                                f"Abnormal condition detected for channel={chnl_item.id} "
                                f"at t={t}; detector_value={NEW_SIGNAL_DETECT_VALUE}"
                            )
                        else:
                            NEW_SIGNAL_DETECT_VALUE = max(0, NEW_SIGNAL_DETECT_VALUE - Settings.NEW_SIGNAL_DETECT_RECOVERY)

                        if NEW_SIGNAL_DETECT_VALUE >= Settings.NEW_SIGNAL_DETECT_THRESHOLD:
                            DETECT_NEW_SIGNAL_FLAG = True
                            NEW_SIGNAL_DETECT_VALUE = 0
                            NEW_SIGNAL_reset_state_id = NEW_SIGNAL_STATE_ID
                            break


                    if IN_RESET_MODE:
                        chnl_item.update_bit(_bit)
                        chnl_item.add_err(_err)

                    elif (ALLOW_NEW_SIGNAL_DETECT and DETECT_NEW_SIGNAL_FLAG and chnl_item.prev_state_id is None):
                        self._print("Triggering new-signal detection")
                        state_id = NEW_SIGNAL_STATE_ID
                        SIGNAL_NUM += 1
                        if MAX_SIGNAL_NUM is not None and SIGNAL_NUM > MAX_SIGNAL_NUM:
                            self._log(
                                f"Reached maximum signal limit at t={t} "
                                f"(signal_num={SIGNAL_NUM}, max_signal_num={MAX_SIGNAL_NUM})",
                                level="WARNING",
                            )
                            self._print(
                                f"Reached maximum signal limit at t={t} "
                                f"(signal_num={SIGNAL_NUM}, max_signal_num={MAX_SIGNAL_NUM})"
                            )
                            NEED_TO_DETECT_NEW_SIGNAL = False
                            SIGNAL_NUM -= 1
                        else:
                            self._log(
                                f"New-signal trigger at t={t}, channel={chnl_item.id}, "
                                f"bits={chnl_item.bits}, bit={_bit}, err={_err}, probability={_pb_value}"
                            )
                            self._print(
                                f"New-signal trigger at t={t}, bits={chnl_item.bits}, "
                                f"pred_end={chnl_item.pred_end}, err={_err:.6f}"
                            )
                            self.draw_signal(visualize=visualize)
                            _ = self._detect_new_signal(chnl_item.pred_end, state_id=state_id)

                            _bit, _err = self._estimate_bit_in_chnl_list(chnl_item, _chnl_end)
                            chnl_item.update_bit(_bit)
                            chnl_item.add_err(_err)

                            if not _:
                                self._print("New signal detection failed")
                                SIGNAL_NUM -= 1
                                cooldown = (
                                    Settings.NEW_SIGNAL_RETRY_COOLDOWN_INTERVALS
                                    * max(
                                        item.interval
                                        for item in self.chnl_pred_list
                                    )
                                )
                                NEW_SIGNAL_RETRY_AFTER = t + cooldown
                                for active_channel in self.chnl_pred_list:
                                    active_channel.reset_abnormal_detector()
                            else:
                                NEW_SIGNAL_RETRY_AFTER = 0
                                for chnl_item in self.chnl_pred_list:
                                    chnl_item.reset_abnormal_detector()

                    else:
                        if self.detect_new_signals and not is_abnormal:
                            chnl_item.add_err(_err)
                        chnl_item.update_bit(_bit)

                    _com_preamble_code = chnl_item.preamble_bits + Settings.CHECK_CODE
                    if (self.detect_new_signals
                            and len(chnl_item.bits) == len(_com_preamble_code)):
                        self._log(f"Channel {chnl_item.id} completed preamble decoding")
                        assert(len(chnl_item.bits) != 0)
                        mismatches = sum(1 for i in range(len(_com_preamble_code)) if chnl_item.bits[i] != _com_preamble_code[i])
                        error_rate = mismatches / len(_com_preamble_code)
                        self._print(f"Channel {chnl_item.id} preamble error rate: {error_rate:.2%}")
                        self._log(
                            f"Channel {chnl_item.id} preamble error rate={error_rate:.2%}; "
                            f"threshold={Settings.ALLOW_BITS_ERRORPEC_IN_DETECT[SIGNAL_NUM - 1]:.2%}"
                        )
                        if error_rate > Settings.ALLOW_BITS_ERRORPEC_IN_DETECT[SIGNAL_NUM - 1]:
                            self._log(
                                f"Channel {chnl_item.id} preamble error rate is too high: {error_rate:.2%}",
                                level="WARNING",
                            )
                            self._print(f"Warning: channel {chnl_item.id} preamble error rate is too high: {error_rate:.2%}")
                            if chnl_item.prev_state_id is not None:
                                reset_state_id = chnl_item.prev_state_id
                                break

            all_channels_finished = all(
                item.pred_end + item.interval > len(self.yRx)
                for item in self.chnl_pred_list
            )
            if all_channels_finished:
                self._clear_status()
                self._print("Decode finished: all channels have been processed")
                self._log("Decode finished: all channels have been processed")
                self.draw_signal(visualize=visualize)
                return [item.bits for item in self.chnl_pred_list]

            if reset_state_id is not None:
                tmp = self.restore_state(reset_state_id)
                if tmp is not None:
                    t = tmp
                    SIGNAL_NUM = len(self.chnl_pred_list)
                    self._log(f"Restored state {reset_state_id} at t={t} due to high preamble error rate")
                    self._print(f"Restored state {reset_state_id} at t={t} due to high preamble error rate")
                    IN_RESET_MODE = True
                    DETECT_NEW_SIGNAL_FLAG = False
                else:
                    DETECT_NEW_SIGNAL_FLAG = False
                    IN_RESET_MODE = False
                    t += 1
                    reset_state_id = None
            elif NEW_SIGNAL_reset_state_id is not None:
                tmp = self.restore_state(NEW_SIGNAL_reset_state_id)
                if tmp is not None:
                    t = tmp
                    SIGNAL_NUM = len(self.chnl_pred_list)
                    self._log(f"Restored state {NEW_SIGNAL_reset_state_id} at t={t} for new-signal detection")
                    self._print(f"Restored state {NEW_SIGNAL_reset_state_id} at t={t} for new-signal detection")
                    IN_RESET_MODE = False
                    DETECT_NEW_SIGNAL_FLAG = True
                else:
                    DETECT_NEW_SIGNAL_FLAG = False
                    IN_RESET_MODE = False
                    t += 1
                    NEW_SIGNAL_reset_state_id = None
            else:
                DETECT_NEW_SIGNAL_FLAG = False
                IN_RESET_MODE = False
                t += 1


        self._print("Decode ended")
        self._log("Decode ended")
        self.draw_signal(visualize=visualize)
        return [item.bits for item in self.chnl_pred_list]

    def draw_signal(self, visualize=False):
        """Log or display the current aggregate channel reconstruction.

        Args:
            visualize (bool): Whether to display the reconstructed waveform in
                a matplotlib window.
        """
        all_chnl_waveform = np.zeros_like(self.yRx, dtype=np.float64)
        for chnl_item in self.chnl_pred_list:
            all_chnl_waveform += chnl_item.pred
        logger.log(self.yRx, description=f"[DynamicDecoder#{self.id}] signal overview", predict_signal=all_chnl_waveform,
                   img_save_subfolder=f"decoder")
        if visualize:
            fig = Plotter.draw_originPic_predictPic(self.yRx, all_chnl_waveform)
            fig.show()


def _configure_candidate_worker(settings):
    """Carry the calling trial's receiver settings into a spawned candidate process."""
    for name, value in settings.items():
        setattr(Settings, name, value)
