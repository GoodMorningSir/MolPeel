"""Repository-root command-line entry point for molpeel."""

from molpeel import cli

run = cli.run


if __name__ == "__main__":
    cli.DEBUG = True
    run()
