import sys

from .logging_setup import make_console_safe

make_console_safe()   # a cp1252 (redirected) Windows console must not crash on names like 'Jiří Procházka'

from .cli import main  # noqa: E402

sys.exit(main())
