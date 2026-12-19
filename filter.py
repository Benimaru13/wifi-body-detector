#Chibueze Benneth
# Learn numpy and implement basic filters using it.
# Moving average filter, median filter, hampel filter, notch filter, exponential filter, and one euro filter
import numpy as np
import math

n1 = np.array([(1,4,1), 
               (1,5,1),
               (5,5,26)], dtype=np.complex128) #dytpe is used to specify the type of the elements
print("array: " , n1)
print("number of dimensions: ", n1.ndim) # returns the number of dimensions
print("shape of array ", n1.shape) # returns num of dimensiosn (n rows, m columns, ...)
print("size of array ", n1.size)
print("\n")

# the arange (a-range not arrange) function also does hte same thign as python's range (start, stop, step). doesn't include hte last number
n2 = np.arange(20).reshape(4,5) # you can reshape into any shape (n , m) as long as n * m = array size
print(n2)
"""
x = np.linspace(0,2*math.pi,10000) # 100 numbers from 0 to 2 pi. in radians
f = np.sin(x) # you can also use the sin function
print (x, f)
"""

n3 = (np.zeros(10).reshape(2,5))
n4 = (np.ones(9).reshape(3,3))
print()
print(n1 * n4) # the elementwise multiplication 
print()
print(n1 @ n4) # the dot product (n1.dot(n2))
print()
print(n4 @ n1) # the dot product n4 @ n1 != n1 @ n4

rg = np.random.default_rng(1)
a = rg.random((3,3)) # generate a random list of dimensions 2 x 3
b = np.ones((3,3), dtype=np.int_)
print (a, "\n")

"""b += a
print (b) # this gives an error because a is not converted to integer type
"""

a += b
print(a)
print(a.sum(axis=0), a.sum(axis=1)) # axis 0 is cols and axis 1 is rows

print(a[0])
for num in a.flat:
    print(num)

