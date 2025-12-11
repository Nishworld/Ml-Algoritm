# 

# class Parent:
#     def show_parent(self):
#         print('this is parent class')
# class Child(Parent):
#     def show_child(self):
#         print('this is the child class')
# obj = Child()
# obj.show_parent()
# obj.show_child()

# class Father:
#     def father_traits(self):
#         print('this is father')
# class Mother:
#     def mother_traits(self):
#         print('this is mother')
# class child(Father,Mother):
#     def child_traits(self):
#         print('this is child')
# obj=child()
# obj.father_traits()
# obj.mother_traits()
# onj.child_traits()

class BankAccount:
    def __init__(self, balance):
        # private variable (hidden)
        self.__balance = balance

    # method to check balance
    def get_balance(self):
        return self.__balance

    # method to deposit money
    def deposit(self, amount):
        if amount > 0:
            self.__balance += amount
            print("Deposited:", amount)
        else:
            print("Invalid deposit amount!")

    # method to withdraw money
    def withdraw(self, amount):
        if 0 < amount <= self.__balance:
            self.__balance -= amount
            print("Withdrawn:", amount)
        else:
            print("Insufficient balance!")

# creating object
acc = BankAccount(1000)

# trying to access balance directly (❌ not allowed)
# print(acc.__balance)   # gives error

# correct way (✅ through methods)
acc.deposit(500)
acc.withdraw(200)
print("Current balance:", acc.get_balance())
