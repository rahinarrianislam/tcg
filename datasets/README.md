# TCG Dataset Registry

This directory documents dataset acquisition, versions,
licenses, local storage conventions and research purposes.

Raw recordings are maintained outside version control.

## Local storage conventions

repository: paths are relative to the TCG repository.

external: paths are relative to TCG_DATA_ROOT, which
defaults to ~/tcg-data.

## Acquisition

List registered datasets:

    venv/bin/python datasets/acquire.py --list

Preview an acquisition command:

    venv/bin/python datasets/acquire.py ludb

Download an entire upstream release into a new directory:

    venv/bin/python datasets/acquire.py ludb \
        --destination /path/to/new/directory --execute

Acquisition downloads the upstream release, not necessarily
the exact subset used by historical experiments.

PTB-XL+ and SADIA acquisition remain disabled pending
verification of their local release or acquisition source.

Review upstream license and citation requirements before use.

## Local verification

Check expected local dataset directories:

    venv/bin/python datasets/verify_local.py

This check establishes local availability, not completeness
or byte-level agreement with upstream releases.

## Licensing

CC BY requires attribution. ODC-BY imposes database
attribution requirements. CC BY-NC-SA additionally
restricts commercial use and imposes share-alike conditions
where applicable.

Dataset licenses do not automatically establish the license
of every downstream model or derived artifact.

SADIA redistribution is not authorized by this registry.
