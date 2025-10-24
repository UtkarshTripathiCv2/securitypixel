import streamlit as st
import numpy as np
from PIL import Image
import io

# Set the page title and a simple explanation
st.set_page_config(page_title="Pixel Value Encryptor", layout="wide")
st.title("Image Pixel Value Encryptor/Decryptor")
st.write("""
    This app allows you to "encrypt" an image by applying a complex algorithm to all its pixel values based on a secret number.
    You can then download a file containing these new pixel values.
    
    To "decrypt," upload that pixel file, enter the *exact* same secret number, and it will reconstruct the original image.
""")

# --- Helper Functions ---

def get_derived_keys(key):
    """
    Derives multiple keys from the single input key using a PRNG
    to ensure a strong avalanche effect.
    """
    key = int(key)
    
    # 1. Set up the PRNG with the key as the seed
    # A small change in 'key' will produce a completely different sequence
    rng = np.random.default_rng(key)
    
    # 2. Generate the keys from the PRNG
    # We cast to standard int64 for compatibility with math operations
    key_add = int(rng.integers(0, 256, dtype=np.int64))
    key_mul = int(rng.integers(0, 128, dtype=np.int64) * 2 + 1) # An odd number between 1 and 255
    key_xor = int(rng.integers(0, 256, dtype=np.int64))
    
    return key_add, key_mul, key_xor

def encrypt_pixels(image_array, key):
    """
    Applies a complex (add, multiply, XOR) operation to each pixel value (R, G, B)
    based on the derived keys.
    """
    key_add, key_mul, key_xor = get_derived_keys(key)
    
    # We use int64 for intermediate calculations to prevent overflow
    processed_array = image_array.astype(np.int64)
    
    # Process R, G, B channels (vectorized)
    # NumPy broadcasts the scalar keys across the entire array slice
    
    # 1. Add
    processed_array[..., :3] = (processed_array[..., :3] + key_add) % 256
    # 2. Multiply
    processed_array[..., :3] = (processed_array[..., :3] * key_mul) % 256
    # 3. XOR
    processed_array[..., :3] = processed_array[..., :3] ^ key_xor
        
    return processed_array.astype(np.uint8)

def decrypt_pixels(pixel_array, key):
    """
    Reverses the complex (add, multiply, XOR) operation on each pixel value (R, G, B).
    """
    key_add, key_mul, key_xor = get_derived_keys(key)
    
    # We need the modular multiplicative inverse of key_mul
    # This works in Python 3.8+
    try:
        # We use the standard int() keys for pow()
        mul_inverse = pow(key_mul, -1, 256)
    except ValueError:
        # This should theoretically not happen since key_mul is always odd
        st.error("Fatal error: Could not compute modular inverse. The key is invalid.")
        return pixel_array # Return original array
        
    # We use int64 for intermediate calculations
    processed_array = pixel_array.astype(np.int64)
    
    # Process R, G, B channels in reverse order of encryption (vectorized)
    
    # 1. Reverse XOR
    processed_array[..., :3] = processed_array[..., :3] ^ key_xor
    # 2. Reverse Multiply
    processed_array[..., :3] = (processed_array[..., :3] * mul_inverse) % 256
    # 3. Reverse Add
    processed_array[..., :3] = (processed_array[..., :3] - key_add + 256) % 256
        
    return processed_array.astype(np.uint8)

# --- Main App ---

# Use tabs for a clean interface
tab1, tab2 = st.tabs(["🔒 Encrypt Image", "🔓 Decrypt Pixel File"])

# --- Encryption Tab ---
with tab1:
    st.header("1. Encrypt an Image")
    
    # File uploader for the image
    uploaded_image = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
    
    # Number input for the secret key
    encrypt_key = st.number_input("Enter your secret key (a number)", min_value=0, value=50, key="encrypt_key")
    st.caption("Tip: Use a large number (e.g., 123456) for more complex encryption.")
    
    if uploaded_image is not None:
        # Open the image using PIL
        image = Image.open(uploaded_image)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image, caption="Original Image", use_container_width=True)
        
        # Convert image to NumPy array
        image_array = np.array(image)
        
        # Check if image has an alpha channel
        if image_array.shape[2] == 4:
            st.info("This image has an Alpha (transparency) channel. It will be preserved but not encrypted.")
        
        # Encrypt the pixels
        encrypted_array = encrypt_pixels(image_array, encrypt_key)
        
        # Convert the modified array back to an image for display
        encrypted_image = Image.fromarray(encrypted_array)
        
        with col2:
            st.image(encrypted_image, caption="\"Encrypted\" Image Preview", use_container_width=True)
        
        st.subheader("Download Your Encrypted Pixel File")
        st.write("This file contains the modified pixel data. You will need this file and your key to decrypt.")
        
        # Save the numpy array to an in-memory file
        buf = io.BytesIO()
        np.save(buf, encrypted_array)
        buf.seek(0)
        
        # Create a download button for the .npy file
        st.download_button(
            label="Download .npy Pixel File",
            data=buf,
            file_name="secret_pixels.npy",
            mime="application/octet-stream"
        )

# --- Decryption Tab ---
with tab2:
    st.header("2. Decrypt a Pixel File")
    
    # File uploader for the .npy file
    uploaded_data = st.file_uploader("Upload your .npy pixel file", type=["npy"])
    
    # Number input for the secret key
    decrypt_key = st.number_input("Enter your secret key (must be the same one)", min_value=0, value=50, key="decrypt_key")
    st.caption("This must be the exact same number used for encryption.")
    
    if uploaded_data is not None:
        # Load the NumPy array from the uploaded file
        try:
            encrypted_array = np.load(uploaded_data)
            
            # Decrypt the pixels
            decrypted_array = decrypt_pixels(encrypted_array, decrypt_key)
            
            # Convert the decrypted array back to an image
            decrypted_image = Image.fromarray(decrypted_array)
            
            st.image(decrypted_image, caption="Decrypted Image", use_container_width=True)
            
            st.success("Image successfully decrypted!")
            
        except Exception as e:
            st.error(f"An error occurred. Are you sure this is a valid .npy file from this app? Error: {e}")


