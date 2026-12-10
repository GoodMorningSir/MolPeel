"""Recover fixed-length payloads from a CSV with one concentration sample per row."""

import argparse
from pathlib import Path

import numpy as np

import molpeel
from molpeel.cli import build_receiver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Headerless, single-column concentration CSV.")
    parser.add_argument("--payload-bits", type=int, required=True,
                        help="Number of uncoded payload bits in each packet.")
    parser.add_argument("--max-transmitters", type=int,
                        help="Optional upper bound on the number of streams to discover.")
    args = parser.parse_args()
    if args.payload_bits < 1 or (args.max_transmitters is not None and args.max_transmitters < 1):
        parser.error("Payload length and transmitter limit must be positive.")
    try:
        column = np.loadtxt(args.trace, delimiter=",", ndmin=2)
    except (OSError, ValueError) as error:
        parser.error(f"Could not read {args.trace}: {error}")
    if column.size == 0 or column.shape[1] != 1 or not np.isfinite(column).all():
        parser.error("Supply one finite concentration value per row, with no header.")

    generator = molpeel.Settings.GENERATOR_BANK[molpeel.Settings.GENERATOR_SIZE]
    mixture = molpeel.yRxData(process_data=column[:, 0])
    receiver = build_receiver(mixture, generator)
    streams = receiver.decode(MAX_SIGNAL_NUM=args.max_transmitters)

    prefix_length = len(molpeel.generate_preamble_bits()) + len(molpeel.Settings.CHECK_CODE)
    constraint_length = len(generator[0])
    coded_length = len(generator) * (args.payload_bits + constraint_length - 1)
    print("stream  start_sample  samples_per_symbol  payload")
    incomplete = False
    for index, (stream, channel) in enumerate(zip(streams, receiver.chnl_pred_list), 1):
        coded = stream[prefix_length:prefix_length + coded_length]
        if len(coded) == coded_length:
            payload = molpeel.viterbi_decode(coded, generator, constraint_length)
        else:
            payload = f"incomplete ({len(coded)}/{coded_length} coded bits)"
            incomplete = True
        print(f"{index:>6}  {channel.start_pos:>12}  {channel.interval:>18}  {payload}")
    if incomplete:
        raise SystemExit("Check the payload length and whether the recording includes each packet's end.")


if __name__ == "__main__":
    main()
