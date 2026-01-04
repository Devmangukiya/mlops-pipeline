from abc import ABC,abstractmethod

## S:1 Define the strategy interface
class PaymentMethod(ABC):
    @abstractmethod
    def pay(self,amount):
        pass


## S:2 Implement Concrete strategies
class CreditCardPayment(PaymentMethod):
    def pay(self,amount):
        return f"Paying {amount} using credit card."
    
class PayPalPayment(PaymentMethod):
    def pay(self,amount):
        return f"Paying {amount} using Paypal"
    
class BitcoinPayment(PaymentMethod):
    def pay(self,amount):
        return f"Paying {amount} using Bitcoin"
    

## S:3 Implement the context
class ShoppingCart:
    def __init__(self,payment_method: PaymentMethod):
        self.payment_method = payment_method

    def checkout(self,amount):
        return self.payment_method.pay(amount)
    
## S:4 Use the strategy in the context
if __name__ == "__main__":
    cart = ShoppingCart(CreditCardPayment())
    print(cart.checkout(1000))

    cart = ShoppingCart(PayPalPayment())
    print(cart.checkout(45))

    cart = ShoppingCart(BitcoinPayment())
    print(cart.checkout(34))
