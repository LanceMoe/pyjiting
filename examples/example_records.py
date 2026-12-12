from dataclasses import dataclass

from pyjiting import jit


@dataclass
class Account:
    balance: int


@jit
def update(account: Account, action: str, amount: int) -> int:
    assert amount >= 0, 'negative amount'
    match action:
        case 'deposit':
            account.balance += amount
        case 'withdraw' if amount <= account.balance:
            account.balance -= amount
        case _:
            return -1
    return account.balance


account = Account(100)
print(update(account, 'deposit', 20))
print(update(account, 'withdraw', 50))
