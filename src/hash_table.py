class HashTable:

    def __init__(self):
        self.data = set()

    def add(self, item):
        self.data.add(item)

    def contains(self, item):
        return item in self.data