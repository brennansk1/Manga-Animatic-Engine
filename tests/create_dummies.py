from PIL import Image
import numpy as np

# Create a dummy image
img = Image.new('RGB', (100, 100), color='white')
img.save('tests/sample_manga/page1.png')

# Create another
img2 = Image.new('RGB', (100, 100), color='gray')
img2.save('tests/sample_manga/page2.png')